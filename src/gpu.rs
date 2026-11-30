//! GPU side: NV12 / P010 frame textures and the upscaling pipeline, drawn
//! straight into egui's render pass through an egui-wgpu paint callback.

use crate::picture::Adjust;
use crate::video::{Frame, Matrix, Transfer};
use bytemuck::{Pod, Zeroable};
use eframe::egui_wgpu::{self, CallbackResources, CallbackTrait, ScreenDescriptor, wgpu};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Scaler {
    Bilinear,
    CatmullRom,
    Lanczos3,
}

impl Scaler {
    pub const ALL: [Scaler; 3] = [Scaler::Bilinear, Scaler::CatmullRom, Scaler::Lanczos3];
    pub fn label(self) -> &'static str {
        match self {
            Scaler::Bilinear => "Bilinear",
            Scaler::CatmullRom => "Catmull-Rom (bicubic)",
            Scaler::Lanczos3 => "Lanczos-3",
        }
    }
    fn id(self) -> u32 {
        match self {
            Scaler::Bilinear => 0,
            Scaler::CatmullRom => 1,
            Scaler::Lanczos3 => 2,
        }
    }
}

/// Mirrors `Params` in upscale.wgsl (128 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    src_size: [f32; 2],
    dst_size: [f32; 2],
    mode: u32,
    srgb_target: u32,
    transfer: u32,
    prim2020: u32,
    kr: f32,
    kb: f32,
    sharpen: f32,
    sdr_white: f32,
    peak: f32,
    y_off: f32,
    y_scale: f32,
    c_mid: f32,
    c_scale: f32,
    sdr_on_hdr: u32,
    /// WGSL aligns the vec4 that follows to 16 bytes.
    _pad: [f32; 2],
    crop: [f32; 4],
    brightness: f32,
    contrast: f32,
    saturation: f32,
    gamma: f32,
    hue_cos: f32,
    hue_sin: f32,
    _pad2: [f32; 2],
}

const PRELUDE_8BIT: &str = "
@group(0) @binding(1) var tex_y: texture_2d<f32>;
@group(0) @binding(2) var tex_uv: texture_2d<f32>;
fn raw_y(p: vec2<i32>) -> f32 { return textureLoad(tex_y, p, 0).r; }
fn raw_uv(p: vec2<i32>) -> vec2<f32> { return textureLoad(tex_uv, p, 0).rg; }
";

// P010 keeps the 10 significant bits at the top of each 16-bit word.
const PRELUDE_10BIT: &str = "
@group(0) @binding(1) var tex_y: texture_2d<u32>;
@group(0) @binding(2) var tex_uv: texture_2d<u32>;
fn raw_y(p: vec2<i32>) -> f32 { return f32(textureLoad(tex_y, p, 0).r >> 6u) / 1023.0; }
fn raw_uv(p: vec2<i32>) -> vec2<f32> { return vec2<f32>(textureLoad(tex_uv, p, 0).rg >> vec2<u32>(6u)) / 1023.0; }
";

/// Pipelines for one bit depth: the horizontal pass into the intermediate
/// texture and the vertical pass into egui's frame.
struct Variant {
    h_pipeline: wgpu::RenderPipeline,
    h_layout: wgpu::BindGroupLayout,
    v_pipeline: wgpu::RenderPipeline,
    v_layout: wgpu::BindGroupLayout,
}

/// The current frame's planes, shared by every output.
struct FrameTextures {
    size: (u32, u32),
    deep: bool,
    /// Bumped whenever the textures are recreated, so outputs rebuild their bind groups.
    generation: u64,
    y: wgpu::Texture,
    uv: wgpu::Texture,
}

/// Horizontal pass output (dst_width x src_height luma) and the vertical pass's
/// bind group, which reads it.
struct Intermediate {
    size: (u32, u32),
    view: wgpu::TextureView,
    v_bind: wgpu::BindGroup,
}

/// Everything that depends on where a picture is drawn: its own uniforms and
/// intermediate texture, so the preview and a projector of a different size do
/// not rebuild each other's resources every frame.
struct Target {
    params: wgpu::Buffer,
    generation: u64,
    h_bind: Option<wgpu::BindGroup>,
    mid: Option<Intermediate>,
}

/// Where a [`Draw`] goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    Preview = 0,
    Projector = 1,
}

/// Long-lived GPU objects, stored in egui-wgpu's callback resources.
struct Resources {
    /// [8-bit, 10-bit]
    variants: [Variant; 2],
    srgb_target: bool,
    textures: Option<FrameTextures>,
    uploaded: u64,
    /// Indexed by [`Output`].
    targets: [Target; 2],
}

const MID_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;

/// Describes the adapter eframe picked, for the stats panel.
pub fn adapter_summary(rs: &egui_wgpu::RenderState) -> (String, String) {
    let info = rs.adapter.get_info();
    let vendor = match info.vendor {
        0x1002 => "AMD",
        0x10DE => "NVIDIA",
        0x8086 => "Intel",
        _ => "Other",
    };
    let driver = [info.driver.as_str(), info.driver_info.as_str()]
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    let backend = format!("{:?}", info.backend);
    (
        info.name.clone(),
        if driver.is_empty() { format!("{vendor} · {backend}") } else { format!("{vendor} · {backend} · {driver}") },
    )
}

fn texture_entry(binding: u32, sample_type: wgpu::TextureSampleType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn make_variant(rs: &egui_wgpu::RenderState, prelude: &str, sample_type: wgpu::TextureSampleType) -> Variant {
    let device = &rs.device;
    let source = format!("{prelude}\n{}", include_str!("upscale.wgsl"));
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("upscale.wgsl"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let params = wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let h_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("upscale h"),
        entries: &[params, texture_entry(1, sample_type), texture_entry(2, sample_type)],
    });
    let v_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("upscale v"),
        entries: &[
            params,
            texture_entry(1, sample_type),
            texture_entry(2, sample_type),
            texture_entry(3, wgpu::TextureSampleType::Float { filterable: false }),
        ],
    });
    let pipeline = |layout: &wgpu::BindGroupLayout, entry: &str, format: wgpu::TextureFormat| {
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("upscale"),
            bind_group_layouts: &[Some(layout)],
            immediate_size: 0,
        });
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(entry),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        })
    };
    Variant {
        h_pipeline: pipeline(&h_layout, "fs_h", MID_FORMAT),
        v_pipeline: pipeline(&v_layout, "fs", rs.target_format),
        h_layout,
        v_layout,
    }
}

pub fn init(rs: &egui_wgpu::RenderState) {
    let variants = [
        make_variant(rs, PRELUDE_8BIT, wgpu::TextureSampleType::Float { filterable: false }),
        make_variant(rs, PRELUDE_10BIT, wgpu::TextureSampleType::Uint),
    ];
    let target = || Target {
        params: rs.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("upscale params"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }),
        generation: 0,
        h_bind: None,
        mid: None,
    };
    rs.renderer.write().callback_resources.insert(Resources {
        variants,
        srgb_target: rs.target_format.is_srgb(),
        textures: None,
        uploaded: 0,
        targets: [target(), target()],
    });
}

/// Colour handling for one draw.
#[derive(Clone, Copy)]
pub struct Colour {
    pub matrix: Matrix,
    pub limited_range: bool,
    pub transfer: Transfer,
    /// Nits shown as SDR white, and the source peak rolled off to it (HDR only).
    pub sdr_white: f32,
    pub peak: f32,
}

/// One draw of the current frame into a rectangle of the window.
pub struct Draw {
    pub output: Output,
    pub frame: Arc<Frame>,
    /// Changes whenever `frame` is a new picture, so it is uploaded only once.
    pub frame_id: u64,
    /// Output size in physical pixels.
    pub dst_size: [f32; 2],
    pub scaler: Scaler,
    pub sharpen: f32,
    pub colour: Colour,
    /// Part of the source shown (x, y, w, h in source pixels), for the aspect modes.
    pub crop: [f32; 4],
    pub adjust: Adjust,
    /// The output is on a display with Windows HDR on: match an SDR monitor's dark levels.
    pub sdr_on_hdr: bool,
}

fn view(t: &wgpu::Texture) -> wgpu::TextureView {
    t.create_view(&Default::default())
}

impl Resources {
    fn ensure_textures(&mut self, device: &wgpu::Device, w: u32, h: u32, deep: bool) {
        if self.textures.as_ref().is_some_and(|t| t.size == (w, h) && t.deep == deep) {
            return;
        }
        let (cw, ch) = Frame::chroma_size(w, h);
        let (fy, fuv) = if deep {
            (wgpu::TextureFormat::R16Uint, wgpu::TextureFormat::Rg16Uint)
        } else {
            (wgpu::TextureFormat::R8Unorm, wgpu::TextureFormat::Rg8Unorm)
        };
        let generation = self.textures.as_ref().map_or(1, |t| t.generation + 1);
        let y = make_texture(device, "luma", w, h, fy, wgpu::TextureUsages::COPY_DST);
        let uv = make_texture(device, "chroma", cw, ch, fuv, wgpu::TextureUsages::COPY_DST);
        self.textures = Some(FrameTextures { size: (w, h), deep, generation, y, uv });
        self.uploaded = 0;
    }

    /// Bind groups and the intermediate texture of one output, rebuilt when the
    /// frame textures or the output size change.
    fn ensure_target(&mut self, device: &wgpu::Device, output: Output, mid_w: u32) {
        let t = self.textures.as_ref().unwrap();
        let variant = &self.variants[t.deep as usize];
        let target = &mut self.targets[output as usize];
        if target.generation != t.generation {
            target.generation = t.generation;
            target.mid = None;
            target.h_bind = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("upscale h"),
                layout: &variant.h_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: target.params.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view(&t.y)) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&view(&t.uv)) },
                ],
            }));
        }
        let size = (mid_w, t.size.1);
        if target.mid.as_ref().is_some_and(|m| m.size == size) {
            return;
        }
        let mid =
            make_texture(device, "horizontal pass", size.0, size.1, MID_FORMAT, wgpu::TextureUsages::RENDER_ATTACHMENT);
        let mid_view = view(&mid);
        let v_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("upscale v"),
            layout: &variant.v_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: target.params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view(&t.y)) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&view(&t.uv)) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&mid_view) },
            ],
        });
        target.mid = Some(Intermediate { size, view: mid_view, v_bind });
    }
}

fn make_texture(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    extra: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | extra,
        view_formats: &[],
    })
}

fn upload(queue: &wgpu::Queue, texture: &wgpu::Texture, data: &[u8], width: u32, height: u32, bpp: u32) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(width * bpp), rows_per_image: Some(height) },
        wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
    );
}

impl CallbackTrait for Draw {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen: &ScreenDescriptor,
        encoder: &mut wgpu::CommandEncoder,
        resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(res) = resources.get_mut::<Resources>() else { return Vec::new() };
        let f = &self.frame;
        let dst_w = (self.dst_size[0] as u32).max(1);
        res.ensure_textures(device, f.width, f.height, f.deep);
        res.ensure_target(device, self.output, dst_w);
        if res.uploaded != self.frame_id {
            let t = res.textures.as_ref().unwrap();
            let (cw, ch) = Frame::chroma_size(f.width, f.height);
            let bytes = if f.deep { 2 } else { 1 };
            upload(queue, &t.y, f.luma(), f.width, f.height, bytes);
            upload(queue, &t.uv, f.chroma(), cw, ch, 2 * bytes);
            res.uploaded = self.frame_id;
        }
        let c = self.colour;
        let (kr, kb) = match c.matrix {
            Matrix::Bt601 => (0.299, 0.114),
            Matrix::Bt709 => (0.2126, 0.0722),
            Matrix::Bt2020 => (0.2627, 0.0593),
        };
        // Code values normalised to the sample's own bit depth.
        let max = if f.deep { 1023.0 } else { 255.0 };
        let steps = if f.deep { 4.0 } else { 1.0 };
        let (y_off, y_scale, c_mid, c_scale) = if c.limited_range {
            (16.0 * steps / max, max / (219.0 * steps), 128.0 * steps / max, max / (224.0 * steps))
        } else {
            (0.0, 1.0, 128.0 * steps / max, 1.0)
        };
        let params = Params {
            src_size: [f.width as f32, f.height as f32],
            dst_size: self.dst_size,
            mode: self.scaler.id(),
            srgb_target: res.srgb_target as u32,
            transfer: match c.transfer {
                Transfer::Sdr => 0,
                Transfer::Pq => 1,
                Transfer::Hlg => 2,
            },
            prim2020: (c.matrix == Matrix::Bt2020) as u32,
            kr,
            kb,
            sharpen: self.sharpen,
            sdr_white: c.sdr_white,
            peak: c.peak,
            y_off,
            y_scale,
            c_mid,
            c_scale,
            sdr_on_hdr: self.sdr_on_hdr as u32,
            _pad: [0.0; 2],
            crop: self.crop,
            brightness: self.adjust.brightness,
            contrast: self.adjust.contrast,
            saturation: self.adjust.saturation,
            gamma: self.adjust.gamma,
            hue_cos: self.adjust.hue.to_radians().cos(),
            hue_sin: self.adjust.hue.to_radians().sin(),
            _pad2: [0.0; 2],
        };
        let target = &res.targets[self.output as usize];
        queue.write_buffer(&target.params, 0, bytemuck::bytes_of(&params));

        // Pass 1: horizontal luma resample, recorded before egui's render pass.
        let t = res.textures.as_ref().unwrap();
        let mid = target.mid.as_ref().unwrap();
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("upscale h"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &mid.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&res.variants[t.deep as usize].h_pipeline);
        pass.set_bind_group(0, target.h_bind.as_ref().unwrap(), &[]);
        pass.draw(0..3, 0..1);
        Vec::new()
    }

    fn paint(
        &self,
        _info: eframe::egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        resources: &CallbackResources,
    ) {
        let Some(res) = resources.get::<Resources>() else { return };
        let target = &res.targets[self.output as usize];
        let (Some(t), Some(mid)) = (res.textures.as_ref(), target.mid.as_ref()) else { return };
        // Pass 2: vertical resample, colour and tone mapping into egui's frame.
        render_pass.set_pipeline(&res.variants[t.deep as usize].v_pipeline);
        render_pass.set_bind_group(0, &mid.v_bind, &[]);
        render_pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both shader variants parse and validate as WGSL (the same checks wgpu runs).
    #[test]
    fn shader_variants_validate() {
        for prelude in [PRELUDE_8BIT, PRELUDE_10BIT] {
            let source = format!("{prelude}\n{}", include_str!("upscale.wgsl"));
            let module =
                naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::default())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{e:?}"));
        }
    }

    /// The Rust uniform struct has exactly the size WGSL lays `Params` out with.
    #[test]
    fn params_layout_matches_wgsl() {
        let source = format!("{PRELUDE_8BIT}\n{}", include_str!("upscale.wgsl"));
        let module = naga::front::wgsl::parse_str(&source).unwrap();
        let span = module
            .types
            .iter()
            .find_map(|(_, t)| match &t.inner {
                naga::TypeInner::Struct { span, .. } if t.name.as_deref() == Some("Params") => Some(*span),
                _ => None,
            })
            .expect("Params in upscale.wgsl");
        assert_eq!(std::mem::size_of::<Params>(), span as usize);
        assert_eq!(std::mem::size_of::<Params>(), 128);
    }
}
