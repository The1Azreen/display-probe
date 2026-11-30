// YUV -> RGB conversion, HDR tone mapping and scaling to the exact size the
// picture is shown at, in two separable passes:
//
//   fs_h: luma, horizontally resampled into an R32Float texture that is
//         dst_width x src_height (gpu.rs records it in egui's encoder);
//   fs:   that texture resampled vertically, chroma (bilinear), sharpening,
//         YUV -> RGB and, for HDR, PQ/HLG -> tone-mapped SDR.
//
// Kernels: bilinear (tent), Catmull-Rom or Lanczos-3. When shrinking, the kernel
// is stretched by the scale factor (up to 3x) so detail is filtered instead of
// aliased; when enlarging, each pass clamps to its two nearest source samples
// against ringing. Separable passes cost (width + height) taps per pixel rather
// than width x height.
//
// gpu.rs prepends one of two preludes defining tex_y / tex_uv and raw_y / raw_uv:
// 8-bit NV12 (R8Unorm + Rg8Unorm) or 10-bit P010 (R16Uint + Rg16Uint).

struct Params {
    src_size: vec2<f32>,
    dst_size: vec2<f32>,
    mode: u32,          // 0 bilinear, 1 Catmull-Rom, 2 Lanczos-3
    srgb_target: u32,   // 1: target is an sRGB format, so write linear light
    transfer: u32,      // 0 SDR, 1 PQ, 2 HLG
    prim2020: u32,      // 1: BT.2020 primaries, converted to BT.709
    kr: f32,
    kb: f32,
    sharpen: f32,
    sdr_white: f32,     // nits that map to SDR white (HDR only)
    peak: f32,          // source peak in nits, rolled off to SDR white
    y_off: f32,         // range expansion: y = (y - y_off) * y_scale
    y_scale: f32,
    c_mid: f32,         //                  c = (c - c_mid) * c_scale
    c_scale: f32,
    sdr_on_hdr: u32,    // 1: the window is on a Windows HDR display (see below)
    crop: vec4<f32>,    // part of the source shown: x, y, width, height (pixels)
    brightness: f32,    // picture adjustments, on the displayed (gamma-encoded) signal
    contrast: f32,
    saturation: f32,
    gamma: f32,
    hue_cos: f32,
    hue_sin: f32,
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0) var<uniform> P: Params;
// Horizontal pass output (vertical pass only).
@group(0) @binding(3) var mid: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

// One triangle covering the viewport.
@vertex
fn vs(@builtin(vertex_index) i: u32) -> VsOut {
    let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var out: VsOut;
    out.pos = vec4<f32>(xy * 2.0 - 1.0, 0.0, 1.0);
    out.uv = vec2<f32>(xy.x, 1.0 - xy.y);
    return out;
}

fn load_y(p: vec2<i32>) -> f32 {
    return raw_y(clamp(p, vec2<i32>(0), vec2<i32>(P.src_size) - 1));
}

fn chroma_size() -> vec2<f32> {
    return ceil(P.src_size * 0.5);
}

fn load_uv(p: vec2<i32>) -> vec2<f32> {
    return raw_uv(clamp(p, vec2<i32>(0), vec2<i32>(chroma_size()) - 1));
}

fn bilinear_uv(uv: vec2<f32>) -> vec2<f32> {
    let p = uv * chroma_size() - 0.5;
    let b = vec2<i32>(floor(p));
    let f = p - floor(p);
    let top = mix(load_uv(b), load_uv(b + vec2<i32>(1, 0)), f.x);
    let bottom = mix(load_uv(b + vec2<i32>(0, 1)), load_uv(b + vec2<i32>(1, 1)), f.x);
    return mix(top, bottom, f.y);
}

fn sinc(x: f32) -> f32 {
    if (abs(x) < 1e-5) { return 1.0; }
    let px = 3.14159265 * x;
    return sin(px) / px;
}

fn kernel(x: f32) -> f32 {
    let a = abs(x);
    if (P.mode == 0u) { return max(1.0 - a, 0.0); }
    if (P.mode == 1u) {
        if (a < 1.0) { return (1.5 * a - 2.5) * a * a + 1.0; }
        if (a < 2.0) { return ((-0.5 * a + 2.5) * a - 4.0) * a + 2.0; }
        return 0.0;
    }
    if (a >= 3.0) { return 0.0; }
    return sinc(x) * sinc(x / 3.0);
}

fn support() -> f32 {
    return select(select(1.0, 2.0, P.mode == 1u), 3.0, P.mode == 2u);
}

// Kernel stretch per axis: 1 when enlarging, the shrink factor (max 3) otherwise.
fn stretch() -> vec2<f32> {
    return clamp(P.crop.zw / P.dst_size, vec2<f32>(1.0), vec2<f32>(3.0));
}

// Pass 1: row `in.pos.y` of the source, resampled to dst_width columns.
@fragment
fn fs_h(in: VsOut) -> @location(0) vec4<f32> {
    let row = i32(in.pos.y);
    let sx = P.crop.x + in.pos.x / P.dst_size.x * P.crop.z - 0.5;
    let base = floor(sx);
    let f = sx - base;
    let ib = i32(base);
    let st = stretch().x;
    let r = i32(ceil(support() * st));
    var sum = 0.0;
    var wsum = 0.0;
    for (var i = 1 - r; i <= r; i++) {
        let w = kernel((f32(i) - f) / st);
        sum += w * load_y(vec2<i32>(ib + i, row));
        wsum += w;
    }
    var v = sum / wsum;
    if (st <= 1.0 && P.mode != 0u) {
        let a = load_y(vec2<i32>(ib, row));
        let b = load_y(vec2<i32>(ib + 1, row));
        v = clamp(v, min(a, b), max(a, b));
    }
    return vec4<f32>(v, 0.0, 0.0, 1.0);
}

fn load_mid(p: vec2<i32>) -> f32 {
    let hi = vec2<i32>(i32(P.dst_size.x), i32(P.src_size.y)) - 1;
    return textureLoad(mid, clamp(p, vec2<i32>(0), hi), 0).r;
}

// Linear interpolation down a column of the horizontal pass (for sharpening).
fn mid_linear(col: i32, sy: f32) -> f32 {
    let b = floor(sy);
    return mix(load_mid(vec2<i32>(col, i32(b))), load_mid(vec2<i32>(col, i32(b) + 1)), sy - b);
}

// Pass 2, luma: the horizontal pass resampled vertically.
fn resample_v(col: i32, sy: f32) -> f32 {
    let base = floor(sy);
    let f = sy - base;
    let ib = i32(base);
    let st = stretch().y;
    let r = i32(ceil(support() * st));
    var sum = 0.0;
    var wsum = 0.0;
    for (var j = 1 - r; j <= r; j++) {
        let w = kernel((f32(j) - f) / st);
        sum += w * load_mid(vec2<i32>(col, ib + j));
        wsum += w;
    }
    let v = sum / wsum;
    if (st <= 1.0 && P.mode != 0u) {
        let a = load_mid(vec2<i32>(col, ib));
        let b = load_mid(vec2<i32>(col, ib + 1));
        return clamp(v, min(a, b), max(a, b));
    }
    return v;
}

// Contrast-limited unsharp mask on luma: neighbours one output pixel across and
// one source row (or output pixel, when shrinking) up and down.
fn sharpen_y(col: i32, sy: f32, y: f32) -> f32 {
    if (P.sharpen <= 0.0) { return y; }
    let t = max(1.0, P.crop.w / P.dst_size.y);
    let n = mid_linear(col, sy - t);
    let s = mid_linear(col, sy + t);
    let e = mid_linear(col + 1, sy);
    let w = mid_linear(col - 1, sy);
    let lo = min(min(min(n, s), min(e, w)), y);
    let hi = max(max(max(n, s), max(e, w)), y);
    let blur = (n + s + e + w) * 0.25;
    return clamp(y + P.sharpen * 1.5 * (y - blur), lo, hi);
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

// Hue and saturation in BT.709 Y'CbCr, then contrast around mid grey,
// brightness and gamma. Mirrored by Adjust::apply in picture.rs.
fn adjust(c: vec3<f32>) -> vec3<f32> {
    let y = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    let cb0 = (c.b - y) / 1.8556;
    let cr0 = (c.r - y) / 1.5748;
    let cb = (cb0 * P.hue_cos - cr0 * P.hue_sin) * P.saturation;
    let cr = (cb0 * P.hue_sin + cr0 * P.hue_cos) * P.saturation;
    let r = y + 1.5748 * cr;
    let b = y + 1.8556 * cb;
    let g = (y - 0.2126 * r - 0.0722 * b) / 0.7152;
    let v = clamp((vec3<f32>(r, g, b) - 0.5) * P.contrast + 0.5 + P.brightness, vec3<f32>(0.0), vec3<f32>(1.0));
    return pow(v, vec3<f32>(1.0 / max(P.gamma, 0.01)));
}

// SMPTE ST 2084 (PQ) signal -> absolute nits.
fn pq_to_nits(e: vec3<f32>) -> vec3<f32> {
    let m1 = 0.1593017578125;
    let m2 = 78.84375;
    let c1 = 0.8359375;
    let c2 = 18.8515625;
    let c3 = 18.6875;
    let p = pow(max(e, vec3<f32>(0.0)), vec3<f32>(1.0 / m2));
    return 10000.0 * pow(max(p - c1, vec3<f32>(0.0)) / (c2 - c3 * p), vec3<f32>(1.0 / m1));
}

// ARIB STD-B67 (HLG) signal -> display nits for a 1000-nit reference display.
fn hlg_to_nits(e: vec3<f32>) -> vec3<f32> {
    let a = 0.17883277;
    let b = 0.28466892;
    let c = 0.55991073;
    let lo = e * e / 3.0;
    let hi = (exp((e - c) / a) + b) / 12.0;
    let scene = select(hi, lo, e <= vec3<f32>(0.5));
    let ys = dot(scene, vec3<f32>(0.2627, 0.6780, 0.0593));
    return 1000.0 * pow(max(ys, 1e-6), 0.2) * scene;
}

// HDR light -> SDR-relative light (SDR white = 1.0). Below a knee the picture
// is left untouched; above it, highlights roll off smoothly so the source peak
// lands exactly on white (BT.2390-style shape, extended Reinhard on the
// excess). Applied to the brightest channel, so hues do not shift.
fn tone_map(nits: vec3<f32>) -> vec3<f32> {
    var rgb = nits;
    if (P.prim2020 == 1u) {
        rgb = vec3<f32>(
            dot(rgb, vec3<f32>(1.6605, -0.5876, -0.0728)),
            dot(rgb, vec3<f32>(-0.1246, 1.1329, -0.0083)),
            dot(rgb, vec3<f32>(-0.0182, -0.1006, 1.1187)));
    }
    rgb = max(rgb, vec3<f32>(0.0)) / P.sdr_white;
    let l = max(max(rgb.r, rgb.g), rgb.b);
    let knee = 0.75;
    let peak = max(P.peak / P.sdr_white, 1.0);
    if (l <= knee || peak <= 1.0) { return min(rgb, vec3<f32>(1.0)); }
    let t = (l - knee) / (1.0 - knee);
    let m = (peak - knee) / (1.0 - knee);
    let mapped = knee + (1.0 - knee) * t * (1.0 + t / (m * m)) / (1.0 + t);
    return min(rgb * (min(mapped, 1.0) / l), vec3<f32>(1.0));
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    let col = min(i32(in.uv.x * P.dst_size.x), i32(P.dst_size.x) - 1);
    let sy = P.crop.y + in.uv.y * P.crop.w - 0.5;
    let y = (sharpen_y(col, sy, resample_v(col, sy)) - P.y_off) * P.y_scale;
    let c = (bilinear_uv((P.crop.xy + in.uv * P.crop.zw) / P.src_size) - P.c_mid) * P.c_scale;
    let kg = 1.0 - P.kr - P.kb;
    let r = y + 2.0 * (1.0 - P.kr) * c.y;
    let b = y + 2.0 * (1.0 - P.kb) * c.x;
    let g = (y - P.kr * r - P.kb * b) / kg;
    let signal = clamp(vec3<f32>(r, g, b), vec3<f32>(0.0), vec3<f32>(1.0));
    // SDR is already display-encoded; HDR is tone-mapped and encoded as sRGB.
    var display = signal;
    if (P.transfer != 0u) {
        let nits = select(hlg_to_nits(signal), pq_to_nits(signal), P.transfer == 1u);
        display = linear_to_srgb(tone_map(nits));
    }
    display = adjust(display);
    // On a display with Windows HDR on, Windows shows SDR pictures with the
    // piecewise sRGB curve, which lifts near-black far above what an SDR monitor
    // (gamma 2.2) shows: noise and dither in dark scenes become visible. Re-encode
    // so the result matches gamma 2.2, as OBS and Elgato Studio do.
    if (P.sdr_on_hdr == 1u) {
        display = linear_to_srgb(pow(display, vec3<f32>(2.2)));
    }
    if (P.srgb_target == 1u) { return vec4<f32>(srgb_to_linear(display), 1.0); }
    return vec4<f32>(display, 1.0);
}
