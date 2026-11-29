//! Picture adjustments and aspect modes, plus a CPU copy of the shader's colour
//! pipeline so screenshots look exactly like the preview.

use crate::gpu::Colour;
use crate::video::{Frame, Matrix, Transfer};
use serde::{Deserialize, Serialize};

/// Brightness / contrast / saturation / gamma / hue, applied to the displayed
/// (gamma-encoded) picture like the equivalent controls in OBS or Elgato Studio.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Adjust {
    /// Added to every channel (-0.5..0.5).
    pub brightness: f32,
    /// Scales around mid grey (0.5..2).
    pub contrast: f32,
    /// 0 is greyscale, 1 unchanged, 2 double.
    pub saturation: f32,
    /// Above 1 brightens mid-tones.
    pub gamma: f32,
    /// Hue rotation in degrees.
    pub hue: f32,
}

impl Default for Adjust {
    fn default() -> Self {
        Self { brightness: 0.0, contrast: 1.0, saturation: 1.0, gamma: 1.0, hue: 0.0 }
    }
}

impl Adjust {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Mirrors `adjust` in upscale.wgsl.
    pub fn apply(&self, c: [f32; 3]) -> [f32; 3] {
        let (s, co) = self.hue.to_radians().sin_cos();
        let y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        let cb = (c[2] - y) / 1.8556;
        let cr = (c[0] - y) / 1.5748;
        let (cb, cr) = ((cb * co - cr * s) * self.saturation, (cb * s + cr * co) * self.saturation);
        let r = y + 1.5748 * cr;
        let b = y + 1.8556 * cb;
        let g = (y - 0.2126 * r - 0.0722 * b) / 0.7152;
        [r, g, b].map(|v| {
            let v = ((v - 0.5) * self.contrast + 0.5 + self.brightness).clamp(0.0, 1.0);
            v.powf(1.0 / self.gamma.max(0.01))
        })
    }
}

/// How the picture fits the window or projector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Aspect {
    /// Whole picture, letterboxed.
    Fit,
    /// Whole picture, stretched to fill.
    Stretch,
    /// Fills the area, cropping the edges.
    Fill,
    /// One source pixel per screen pixel, centred (cropped if larger).
    Native,
}

impl Aspect {
    pub const ALL: [Aspect; 4] = [Aspect::Fit, Aspect::Stretch, Aspect::Fill, Aspect::Native];
    pub fn label(self) -> &'static str {
        match self {
            Aspect::Fit => "Fit (letterbox)",
            Aspect::Stretch => "Stretch",
            Aspect::Fill => "Fill (crop)",
            Aspect::Native => "1:1 pixels",
        }
    }
}

/// Where the picture goes inside `area` (physical pixels: x, y, w, h) and which
/// part of the `src` frame it shows (crop: x, y, w, h in source pixels).
pub fn layout(aspect: Aspect, area: [f32; 4], src: [f32; 2]) -> ([f32; 4], [f32; 4]) {
    let [ax, ay, aw, ah] = area;
    let full = [0.0, 0.0, src[0], src[1]];
    let src_aspect = src[0] / src[1];
    let (w, h, crop) = match aspect {
        Aspect::Fit => {
            let (w, h) = if aw / ah > src_aspect { (ah * src_aspect, ah) } else { (aw, aw / src_aspect) };
            (w, h, full)
        }
        Aspect::Stretch => (aw, ah, full),
        Aspect::Fill => {
            let area_aspect = aw / ah;
            let crop = if area_aspect > src_aspect {
                let ch = src[0] / area_aspect;
                [0.0, (src[1] - ch) / 2.0, src[0], ch]
            } else {
                let cw = src[1] * area_aspect;
                [(src[0] - cw) / 2.0, 0.0, cw, src[1]]
            };
            (aw, ah, crop)
        }
        Aspect::Native => {
            let (w, h) = (src[0].min(aw.floor()), src[1].min(ah.floor()));
            (w, h, [((src[0] - w) / 2.0).floor(), ((src[1] - h) / 2.0).floor(), w, h])
        }
    };
    let (w, h) = (w.floor().max(1.0), h.floor().max(1.0));
    let x = (ax + (aw - w) / 2.0).round();
    let y = (ay + (ah - h) / 2.0).round();
    ([x, y, w, h], crop)
}

/// The frame as 8-bit sRGB (rgb24), converted exactly as the shader does it,
/// including HDR tone mapping and `adjust`. Uses every CPU core.
pub fn to_rgb(frame: &Frame, colour: &Colour, adjust: &Adjust) -> Vec<u8> {
    let (w, h) = (frame.width as usize, frame.height as usize);
    let (cw, ch) = Frame::chroma_size(frame.width, frame.height);
    let (cw, ch) = (cw as usize, ch as usize);
    let deep = frame.deep;
    let (luma, chroma) = (frame.luma(), frame.chroma());
    let max = if deep { 1023.0 } else { 255.0 };
    let sample = |plane: &[u8], i: usize| -> f32 {
        if deep {
            (u16::from_le_bytes([plane[2 * i], plane[2 * i + 1]]) >> 6) as f32 / max
        } else {
            plane[i] as f32 / max
        }
    };
    let (kr, kb) = match colour.matrix {
        Matrix::Bt601 => (0.299, 0.114),
        Matrix::Bt709 => (0.2126, 0.0722),
        Matrix::Bt2020 => (0.2627, 0.0593),
    };
    let steps = if deep { 4.0 } else { 1.0 };
    let (y_off, y_scale, c_mid, c_scale) = if colour.limited_range {
        (16.0 * steps / max, max / (219.0 * steps), 128.0 * steps / max, max / (224.0 * steps))
    } else {
        (0.0, 1.0, 128.0 * steps / max, 1.0)
    };
    let uv_at = |x: usize, y: usize| -> [f32; 2] {
        let (x, y) = (x.min(cw - 1), y.min(ch - 1));
        let i = y * cw + x;
        [sample(chroma, 2 * i), sample(chroma, 2 * i + 1)]
    };
    let pixel = |x: usize, y: usize| -> [u8; 3] {
        let yv = (sample(luma, y * w + x) - y_off) * y_scale;
        // Bilinear chroma, sited like the shader's (pixel centres).
        let px = ((x as f32 + 0.5) / 2.0 - 0.5).max(0.0);
        let py = ((y as f32 + 0.5) / 2.0 - 0.5).max(0.0);
        let (bx, by) = (px.floor() as usize, py.floor() as usize);
        let (fx, fy) = (px.fract(), py.fract());
        let mix = |a: [f32; 2], b: [f32; 2], t: f32| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
        let top = mix(uv_at(bx, by), uv_at(bx + 1, by), fx);
        let bottom = mix(uv_at(bx, by + 1), uv_at(bx + 1, by + 1), fx);
        let uv = mix(top, bottom, fy);
        let (cb, cr) = ((uv[0] - c_mid) * c_scale, (uv[1] - c_mid) * c_scale);
        let r = yv + 2.0 * (1.0 - kr) * cr;
        let b = yv + 2.0 * (1.0 - kb) * cb;
        let g = (yv - kr * r - kb * b) / (1.0 - kr - kb);
        let signal = [r, g, b].map(|v| v.clamp(0.0, 1.0));
        let display = match colour.transfer {
            Transfer::Sdr => signal,
            Transfer::Pq => tone_map(signal.map(pq_to_nits), colour).map(linear_to_srgb),
            Transfer::Hlg => tone_map(hlg_to_nits(signal), colour).map(linear_to_srgb),
        };
        adjust.apply(display).map(|v| (v * 255.0 + 0.5) as u8)
    };

    let mut out = vec![0u8; w * h * 3];
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let rows_per = h.div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (chunk_index, chunk) in out.chunks_mut(rows_per * w * 3).enumerate() {
            let pixel = &pixel;
            scope.spawn(move || {
                for (i, px) in chunk.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    let y = chunk_index * rows_per + i / w;
                    px.copy_from_slice(&pixel(i % w, y));
                }
            });
        }
    });
    out
}

fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

fn pq_to_nits(e: f32) -> f32 {
    let (m1, m2, c1, c2, c3) = (0.159_301_76, 78.84375, 0.8359375, 18.851_563, 18.6875);
    let p = e.max(0.0).powf(1.0 / m2);
    10000.0 * ((p - c1).max(0.0) / (c2 - c3 * p)).powf(1.0 / m1)
}

fn hlg_to_nits(e: [f32; 3]) -> [f32; 3] {
    let (a, b, c) = (0.178_832_77, 0.284_668_92, 0.559_910_7);
    let scene = e.map(|v| if v <= 0.5 { v * v / 3.0 } else { (((v - c) / a).exp() + b) / 12.0 });
    let ys = 0.2627 * scene[0] + 0.6780 * scene[1] + 0.0593 * scene[2];
    let gain = 1000.0 * ys.max(1e-6).powf(0.2);
    scene.map(|v| v * gain)
}

/// Mirrors `tone_map` in upscale.wgsl.
fn tone_map(nits: [f32; 3], colour: &Colour) -> [f32; 3] {
    let mut rgb = nits;
    if colour.matrix == Matrix::Bt2020 {
        let [r, g, b] = rgb;
        rgb = [
            1.6605 * r - 0.5876 * g - 0.0728 * b,
            -0.1246 * r + 1.1329 * g - 0.0083 * b,
            -0.0182 * r - 0.1006 * g + 1.1187 * b,
        ];
    }
    let rgb = rgb.map(|v| v.max(0.0) / colour.sdr_white);
    let l = rgb[0].max(rgb[1]).max(rgb[2]);
    let knee = 0.75;
    let peak = (colour.peak / colour.sdr_white).max(1.0);
    if l <= knee || peak <= 1.0 {
        return rgb.map(|v| v.min(1.0));
    }
    let t = (l - knee) / (1.0 - knee);
    let m = (peak - knee) / (1.0 - knee);
    let mapped = knee + (1.0 - knee) * t * (1.0 + t / (m * m)) / (1.0 + t);
    rgb.map(|v| (v * (mapped.min(1.0) / l)).min(1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_adjust_is_identity() {
        for c in [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.2, 0.5, 0.9]] {
            let out = Adjust::default().apply(c);
            for i in 0..3 {
                assert!((out[i] - c[i]).abs() < 1e-4, "{c:?} -> {out:?}");
            }
        }
    }

    #[test]
    fn layouts_fit_the_area() {
        let area = [0.0, 0.0, 1000.0, 1000.0];
        let src = [1920.0, 1080.0];
        let (dst, crop) = layout(Aspect::Fit, area, src);
        assert_eq!((dst[2], dst[3]), (1000.0, 562.0));
        assert_eq!(crop, [0.0, 0.0, 1920.0, 1080.0]);
        let (dst, crop) = layout(Aspect::Fill, area, src);
        assert_eq!((dst[2], dst[3]), (1000.0, 1000.0));
        assert_eq!((crop[2], crop[3]), (1080.0, 1080.0));
        let (dst, crop) = layout(Aspect::Native, area, src);
        assert_eq!((dst[2], dst[3]), (1000.0, 1000.0));
        assert_eq!(crop, [460.0, 40.0, 1000.0, 1000.0]);
    }

    /// Limited-range BT.709 white and black come out as 255 and 0.
    #[test]
    fn nv12_white_and_black() {
        let (w, h) = (4u32, 2u32);
        let mut data = vec![235u8; 4];
        data.extend([16u8; 4]);
        data.extend([128u8; 4]);
        let frame = Frame { time: 0.0, width: w, height: h, deep: false, data };
        let colour = Colour {
            matrix: Matrix::Bt709,
            limited_range: true,
            transfer: Transfer::Sdr,
            sdr_white: 203.0,
            peak: 1000.0,
        };
        let rgb = to_rgb(&frame, &colour, &Adjust::default());
        assert_eq!(&rgb[..3], &[255, 255, 255]);
        assert_eq!(&rgb[12..15], &[0, 0, 0]);
    }
}
