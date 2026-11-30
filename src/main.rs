//! display-probe: a GPU video player and capture-card viewer with real-time
//! upscaling and the fpsprobe look.
//!
//! FFmpeg (on PATH) decodes files or reads a capture card (DirectShow) to NV12 /
//! P010 on a background thread; wgpu converts, tone-maps HDR and upscales each
//! frame to the exact window size inside egui's render pass, on AMD, Intel and
//! NVIDIA alike (DirectX 12 or Vulkan). A second FFmpeg feeds audio to cpal.

#![windows_subsystem = "windows"]

mod audio;
mod gpu;
mod monitors;
mod picture;
mod record;
mod theme;
mod video;

use audio::Audio;
use eframe::egui::{self, Color32, RichText};
use gpu::Scaler;
use picture::{Adjust, Aspect};
use record::{Container, ImageFormat, RecordConfig, Recorder};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};
use video::{CaptureConfig, Decoder, Frame, Input, Mode, Source, Transfer};

/// Default and minimum window sizes, in points.
const WINDOW_SIZE: [f32; 2] = [1440.0, 860.0];
const MIN_WINDOW_SIZE: [f32; 2] = [720.0, 420.0];

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size(WINDOW_SIZE)
            .with_min_inner_size(MIN_WINDOW_SIZE)
            .with_title("display-probe")
            .with_drag_and_drop(true),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    eframe::run_native("display-probe", options, Box::new(|cc| Ok(Box::new(App::new(cc)?))))
}

/// The last capture setup, remembered so the dialog opens on it.
#[derive(Clone, Default, Serialize, Deserialize)]
struct SavedCapture {
    video: String,
    audio: Option<String>,
    width: u32,
    height: u32,
    fps: f64,
}

/// Remembered between sessions.
#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
struct Settings {
    /// Off: plain bilinear scaling, no sharpening (what a normal player shows).
    upscaler: bool,
    scaler: Scaler,
    sharpen: f32,
    hw_decode: bool,
    last_dir: Option<PathBuf>,
    volume: f32,
    muted: bool,
    /// HDR -> SDR: nits shown as SDR white, and the source peak rolled off to it.
    sdr_white: f32,
    hdr_peak: f32,
    capture: Option<SavedCapture>,
    /// Start the last capture device when the app opens.
    auto_start: bool,
    aspect: Aspect,
    adjust: Adjust,
    record_folder: PathBuf,
    container: Container,
    /// FFmpeg encoder name; empty picks the first that works.
    encoder: String,
    bitrate_mbps: u32,
    record_audio: bool,
    shot_folder: PathBuf,
    shot_format: ImageFormat,
    /// Audio output device name; `None` is the Windows default.
    audio_output: Option<String>,
    /// On displays with Windows HDR on, show dark levels like an SDR monitor.
    hdr_fix: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            upscaler: true,
            scaler: Scaler::Lanczos3,
            sharpen: 0.3,
            hw_decode: true,
            last_dir: None,
            volume: 0.8,
            muted: false,
            sdr_white: 203.0,
            hdr_peak: 1000.0,
            capture: None,
            auto_start: true,
            aspect: Aspect::Fit,
            adjust: Adjust::default(),
            record_folder: record::default_folder("Videos"),
            container: Container::Mp4,
            encoder: String::new(),
            bitrate_mbps: 40,
            record_audio: true,
            shot_folder: record::default_folder("Pictures"),
            shot_format: ImageFormat::Png,
            audio_output: None,
            hdr_fix: true,
        }
    }
}

/// Media clock. With audio it follows the samples the device has played, so the
/// picture stays in sync with the sound; without audio it follows wall time.
struct Clock {
    origin: f64,
    started: Option<Instant>,
    audio: Option<Arc<audio::Shared>>,
}

impl Clock {
    fn new(at: f64, audio: Option<Arc<audio::Shared>>) -> Self {
        Self { origin: at, started: None, audio }
    }
    fn position(&self) -> f64 {
        match &self.audio {
            Some(a) => self.origin + a.played_secs(),
            None => self.origin + self.started.map_or(0.0, |s| s.elapsed().as_secs_f64()),
        }
    }
    fn run(&mut self, running: bool) {
        match &self.audio {
            Some(a) => a.set_paused(!running),
            None if running && self.started.is_none() => self.started = Some(Instant::now()),
            None if !running && self.started.is_some() => {
                self.origin = self.position();
                self.started = None;
            }
            None => {}
        }
    }
    fn set(&mut self, t: f64) {
        match &self.audio {
            Some(a) => self.origin = t - a.played_secs(),
            None => {
                self.origin = t;
                if self.started.is_some() {
                    self.started = Some(Instant::now());
                }
            }
        }
    }
    /// The audio has run out (shorter than the video): continue on wall time.
    fn detach_audio(&mut self, running: bool) {
        if self.audio.is_some() {
            self.origin = self.position();
            self.audio = None;
            self.started = running.then(Instant::now);
        }
    }
}

/// Frames shown per second and frames skipped.
#[derive(Default)]
struct Stats {
    window_start: Option<Instant>,
    shown_in_window: u32,
    shown_fps: f64,
    dropped: u64,
}

/// A message for the user and whether it is an error.
type Notice = (String, bool);

/// DirectShow (video, audio) device names.
type DeviceLists = (Vec<String>, Vec<String>);

/// The capture-card dialog. Device and mode lists come from FFmpeg in the background.
#[derive(Default)]
struct CaptureDialog {
    open: bool,
    devices: Option<(Vec<String>, Vec<String>)>,
    devices_job: Option<Receiver<anyhow::Result<DeviceLists>>>,
    modes: Vec<Mode>,
    modes_for: String,
    modes_job: Option<Receiver<anyhow::Result<Vec<Mode>>>>,
    video: String,
    audio: Option<String>,
    mode: usize,
    fps: f64,
    error: String,
}

struct App {
    settings: Settings,
    gpu_name: String,
    gpu_detail: String,
    source: Option<Source>,
    decoder: Option<Decoder>,
    audio: Option<Audio>,
    audio_note: String,
    clock: Clock,
    playing: bool,
    current: Option<Arc<Frame>>,
    pending: Option<Arc<Frame>>,
    frame_id: u64,
    /// Show the next decoded frame even if it is not due yet (after open / seek).
    need_first: bool,
    ended: bool,
    /// Seek bar position while it is being dragged.
    scrub: Option<f64>,
    stats: Stats,
    status: String,
    /// Picture size in physical pixels at the last layout, for the side panel.
    /// Picture size in physical pixels and its scale from the source.
    out_px: Option<([u32; 2], f32)>,
    capture: CaptureDialog,
    /// The restored window size has been checked.
    window_checked: bool,
    /// Fullscreen projector (video only) on this monitor, like OBS's projector.
    projector: Option<monitors::Monitor>,
    recorder: Option<Recorder>,
    /// Video encoders that work on this PC (probed in the background).
    encoders: Option<Vec<String>>,
    encoders_job: Option<Receiver<Vec<String>>>,
    /// Audio output devices, refreshed when the settings open.
    outputs: Vec<String>,
    settings_open: bool,
    /// Short message shown over the video (saved files, errors) and when it appeared.
    notice: Option<(String, bool, Instant)>,
    /// Background jobs (screenshots, finishing recordings) report here.
    notices: (Sender<Notice>, Receiver<Notice>),
    egui_ctx: egui::Context,
    /// No device remembered yet: start the first capture card the device list finds.
    auto_pick: bool,
    /// Displays with Windows HDR on, and the one the main window is on (checked every 2 s).
    hdr_devices: Vec<String>,
    main_device: Option<String>,
    displays_checked: Option<Instant>,
}

impl App {
    fn new(cc: &eframe::CreationContext) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        theme::apply(&cc.egui_ctx);
        let rs = cc.wgpu_render_state.as_ref().ok_or("display-probe needs the wgpu renderer")?;
        gpu::init(rs);
        let (gpu_name, gpu_detail) = gpu::adapter_summary(rs);
        let settings = cc.storage.and_then(|s| eframe::get_value(s, eframe::APP_KEY)).unwrap_or_default();
        let mut app = Self {
            settings,
            gpu_name,
            gpu_detail,
            source: None,
            decoder: None,
            audio: None,
            audio_note: String::new(),
            clock: Clock::new(0.0, None),
            playing: false,
            current: None,
            pending: None,
            frame_id: 0,
            need_first: false,
            ended: false,
            scrub: None,
            stats: Stats::default(),
            status: "Open a video, start a capture card, or drop a file on the window.".into(),
            out_px: None,
            capture: CaptureDialog::default(),
            window_checked: false,
            projector: None,
            recorder: None,
            encoders: None,
            encoders_job: None,
            outputs: Vec::new(),
            settings_open: false,
            notice: None,
            notices: channel(),
            egui_ctx: cc.egui_ctx.clone(),
            auto_pick: false,
            hdr_devices: Vec::new(),
            main_device: None,
            displays_checked: None,
        };
        app.load_devices();
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            let _ = tx.send(record::working_encoders());
        });
        app.encoders_job = Some(rx);
        // display-probe [video.mp4 | --capture "Elgato 4K X"] [--projector 2]
        // A bare path is also how Windows "Open with" passes the file. --projector
        // takes the display number Windows shows (Display 2 -> 2).
        let mut args = std::env::args_os().skip(1);
        let mut opened = false;
        while let Some(arg) = args.next() {
            if arg == "--capture" {
                if let Some(name) = args.next() {
                    app.start_capture_by_name(&name.to_string_lossy());
                    opened = true;
                }
            } else if arg == "--projector" {
                let wanted = args.next().map(|n| format!("Display {}", n.to_string_lossy()));
                app.projector = monitors::list().into_iter().find(|m| Some(&m.name) == wanted.as_ref());
            } else {
                app.open(Path::new(&arg));
                opened = true;
            }
        }
        // Otherwise show the live picture straight away, like OBS or Elgato Studio:
        // the last device, or on a first run the first capture card found.
        let saved = app.settings.capture.clone().filter(|c| !c.video.is_empty());
        app.auto_pick = !opened && app.settings.auto_start && saved.is_none();
        if !opened
            && app.settings.auto_start
            && let Some(c) = saved
        {
            app.open_capture(CaptureConfig {
                video: c.video,
                audio: c.audio,
                width: c.width,
                height: c.height,
                fps: c.fps,
            });
        }
        Ok(app)
    }

    /// Starts `name` with the remembered mode when it matches, else its best mode,
    /// and the audio input whose name contains the device name.
    fn start_capture_by_name(&mut self, name: &str) {
        let audios = match &self.capture.devices {
            Some((_, a)) => a.clone(),
            None => video::list_devices().map(|(_, a)| a).unwrap_or_default(),
        };
        let audio = audios.into_iter().find(|a| a.contains(name));
        let saved = self.settings.capture.clone().filter(|c| c.video == name);
        let (width, height, fps) = match &saved {
            Some(c) => (c.width, c.height, c.fps),
            None => best_mode(name),
        };
        let audio = saved.map_or(audio, |c| c.audio);
        self.open_capture(CaptureConfig { video: name.to_string(), audio, width, height, fps });
    }

    fn volume(&self) -> f32 {
        if self.settings.muted { 0.0 } else { self.settings.volume }
    }

    fn close(&mut self) {
        self.stop_recording();
        self.decoder = None;
        self.audio = None;
        self.source = None;
        self.current = None;
        self.pending = None;
        self.playing = false;
        self.clock = Clock::new(0.0, None);
    }

    fn open(&mut self, path: &Path) {
        self.close();
        match video::probe(path) {
            Ok(info) => {
                self.settings.last_dir = path.parent().map(Path::to_path_buf);
                self.status = String::new();
                self.source = Some(Source { input: Input::File(path.to_path_buf()), info });
                self.stats = Stats::default();
                self.playing = true;
                self.restart(0.0);
            }
            Err(e) => self.status = format!("Could not open {}: {e:#}", path.display()),
        }
    }

    fn open_capture(&mut self, cfg: CaptureConfig) {
        self.close();
        self.settings.capture = Some(SavedCapture {
            video: cfg.video.clone(),
            audio: cfg.audio.clone(),
            width: cfg.width,
            height: cfg.height,
            fps: cfg.fps,
        });
        self.status = String::new();
        self.source = Some(Source { info: video::capture_info(&cfg), input: Input::Capture(cfg) });
        self.stats = Stats::default();
        self.playing = true;
        self.restart(0.0);
    }

    /// (Re)starts decoding and audio at `at` seconds.
    fn restart(&mut self, at: f64) {
        let Some(src) = &self.source else { return };
        self.decoder = None;
        self.audio = None;
        self.pending = None;
        self.ended = false;
        self.need_first = true;
        match Decoder::start(src, at, self.settings.hw_decode) {
            Ok(d) => self.decoder = Some(d),
            Err(e) => self.status = format!("{e:#}"),
        }
        // Audio waits (paused) until the first picture arrives, so both start together.
        self.audio_note.clear();
        match Audio::start(src, at, self.volume(), true, self.settings.audio_output.as_deref()) {
            Ok(a) => self.audio = a,
            Err(e) => self.audio_note = format!("No sound: {e:#}"),
        }
        // Live audio is not a clock: the newest frame is always shown.
        let clock_audio = if src.live() { None } else { self.audio.as_ref().map(|a| a.shared.clone()) };
        self.clock = Clock::new(at, clock_audio);
    }

    fn duration(&self) -> f64 {
        self.source.as_ref().and_then(|s| s.info.duration).unwrap_or(0.0)
    }

    fn live(&self) -> bool {
        self.source.as_ref().is_some_and(Source::live)
    }

    fn seek(&mut self, t: f64) {
        if self.live() {
            return;
        }
        let t = t.clamp(0.0, self.duration().max(0.0));
        self.restart(t);
    }

    fn toggle_play(&mut self) {
        if self.source.is_none() || self.live() {
            return;
        }
        if self.playing {
            self.playing = false;
            self.clock.run(false);
        } else {
            self.playing = true;
            if self.ended {
                self.restart(0.0);
            } else if !self.need_first {
                self.clock.run(true);
            }
        }
    }

    /// Takes every frame that is due; the newest one is shown and any older ones
    /// it overtook count as dropped. Live sources always show the newest frame.
    fn advance(&mut self) {
        let Some(dec) = &self.decoder else { return };
        let live = self.live();
        let now = self.clock.position();
        let mut shown = 0;
        loop {
            let next = match self.pending.take() {
                Some(f) => Some(f),
                None => match dec.try_next() {
                    Ok(f) => f,
                    Err(()) => {
                        self.ended = true;
                        None
                    }
                },
            };
            match next {
                Some(f) if live || self.need_first || (self.playing && f.time <= now) => {
                    if self.need_first {
                        self.need_first = false;
                        self.clock.set(f.time);
                        if self.playing {
                            self.clock.run(true);
                            if let Some(a) = &self.audio {
                                a.shared.set_paused(false);
                            }
                        }
                    }
                    self.current = Some(f);
                    self.frame_id += 1;
                    shown += 1;
                }
                Some(f) => {
                    self.pending = Some(f);
                    break;
                }
                None => break,
            }
        }
        if shown > 1 {
            self.stats.dropped += shown - 1;
        }
        if shown > 0 {
            self.stats.shown_in_window += 1;
        }
        let start = *self.stats.window_start.get_or_insert_with(Instant::now);
        if start.elapsed() >= Duration::from_secs(1) {
            self.stats.shown_fps = self.stats.shown_in_window as f64 / start.elapsed().as_secs_f64();
            self.stats.shown_in_window = 0;
            self.stats.window_start = Some(Instant::now());
        }
        if self.audio.as_ref().is_some_and(|a| a.shared.drained()) && !live {
            self.clock.detach_audio(self.playing);
        }
        if self.ended && self.pending.is_none() {
            if live {
                self.status =
                    "Capture stopped: the device is busy in another app, disconnected, or does not support this mode."
                        .into();
                self.decoder = None;
                self.audio = None;
            } else if self.playing {
                self.playing = false;
                self.clock.run(false);
            }
        }
    }

    /// Restarts sound on the chosen output device.
    fn restart_audio(&mut self) {
        if self.live() {
            let Some(src) = &self.source else { return };
            self.audio = None;
            self.audio_note.clear();
            match Audio::start(src, 0.0, self.volume(), false, self.settings.audio_output.as_deref()) {
                Ok(a) => self.audio = a,
                Err(e) => self.audio_note = format!("No sound: {e:#}"),
            }
        } else if self.source.is_some() {
            let at = self.current.as_ref().map_or(0.0, |f| f.time);
            self.restart(at);
        }
    }

    /// Which display the main window is on and which displays have HDR on.
    fn check_displays(&mut self, ctx: &egui::Context) {
        if self.displays_checked.is_some_and(|t| t.elapsed() < Duration::from_secs(2)) {
            return;
        }
        self.displays_checked = Some(Instant::now());
        self.hdr_devices = monitors::hdr_displays();
        let (rect, ppp) = ctx.input(|i| (i.viewport().outer_rect, i.viewport().native_pixels_per_point));
        if let (Some(rect), Some(ppp)) = (rect, ppp) {
            let c = rect.center() * ppp;
            self.main_device = monitors::device_at(c.x as i32, c.y as i32);
        }
    }

    fn on_hdr_display(&self, output: gpu::Output) -> bool {
        let device = match output {
            gpu::Output::Preview => self.main_device.clone(),
            gpu::Output::Projector => self.projector.as_ref().map(|m| m.device.clone()),
        };
        self.settings.hdr_fix && device.is_some_and(|d| self.hdr_devices.contains(&d))
    }

    fn fullscreen(ctx: &egui::Context) -> bool {
        ctx.input(|i| i.viewport().fullscreen.unwrap_or(false))
    }

    fn notify(&mut self, text: impl Into<String>, error: bool) {
        self.notice = Some((text.into(), error, Instant::now()));
    }

    /// Runs `job` on a background thread and shows its message when it is done.
    fn background(&self, job: impl FnOnce() -> (String, bool) + Send + 'static) {
        let tx = self.notices.0.clone();
        let ctx = self.egui_ctx.clone();
        std::thread::spawn(move || {
            let _ = tx.send(job());
            ctx.request_repaint();
        });
    }

    fn colour(&self, src: &Source) -> gpu::Colour {
        gpu::Colour {
            matrix: src.info.matrix,
            limited_range: src.info.limited_range,
            transfer: src.info.transfer,
            sdr_white: self.settings.sdr_white,
            peak: self.settings.hdr_peak,
        }
    }

    /// Saves the current frame at full resolution, as it is shown.
    fn screenshot(&mut self) {
        let (Some(frame), Some(src)) = (self.current.clone(), &self.source) else {
            self.notify("Nothing to save yet: open a video or start a capture.", true);
            return;
        };
        let colour = self.colour(src);
        let adjust = self.settings.adjust;
        let (folder, format) = (self.settings.shot_folder.clone(), self.settings.shot_format);
        self.background(move || match record::screenshot(&frame, &colour, &adjust, &folder, format) {
            Ok(path) => (format!("Screenshot saved: {}", path.display()), false),
            Err(e) => (format!("Screenshot failed: {e:#}"), true),
        });
    }

    fn encoder(&self) -> String {
        let working = self.encoders.clone().unwrap_or_default();
        if !self.settings.encoder.is_empty() && (self.encoders.is_none() || working.contains(&self.settings.encoder)) {
            return self.settings.encoder.clone();
        }
        working.into_iter().next().unwrap_or_else(|| "libx264".into())
    }

    fn toggle_recording(&mut self) {
        if self.recorder.is_some() {
            self.stop_recording();
        } else {
            self.start_recording();
        }
    }

    fn start_recording(&mut self) {
        let (Some(src), Some(dec)) = (&self.source, &self.decoder) else {
            self.notify("Start a capture card first.", true);
            return;
        };
        let Input::Capture(c) = &src.input else {
            self.notify("Recording is for capture cards; this is already a file.", true);
            return;
        };
        let cfg = RecordConfig {
            folder: self.settings.record_folder.clone(),
            container: self.settings.container,
            encoder: self.encoder(),
            bitrate_mbps: self.settings.bitrate_mbps,
            audio: if self.settings.record_audio { c.audio.clone() } else { None },
        };
        match Recorder::start(&cfg, src.info.width, src.info.height, src.info.fps) {
            Ok((rec, tap)) => {
                *dec.tap.lock().unwrap() = Some(tap);
                self.recorder = Some(rec);
            }
            Err(e) => self.notify(format!("Could not record: {e:#}"), true),
        }
    }

    /// Stops recording; the file is finished in the background.
    fn stop_recording(&mut self) {
        if let Some(dec) = &self.decoder {
            dec.tap.lock().unwrap().take();
        }
        if let Some(rec) = self.recorder.take() {
            self.notify(format!("Finishing {}…", rec.path.display()), false);
            self.background(move || match rec.finish() {
                Ok(path) => (format!("Recording saved: {}", path.display()), false),
                Err(e) => (format!("{e:#}"), true),
            });
        }
    }

    /// Lists capture devices in the background (for the device menu and dialog).
    fn load_devices(&mut self) {
        if self.capture.devices_job.is_some() {
            return;
        }
        let (tx, rx) = channel();
        let ctx = self.egui_ctx.clone();
        std::thread::spawn(move || {
            let _ = tx.send(video::list_devices());
            ctx.request_repaint();
        });
        self.capture.devices_job = Some(rx);
    }

    /// The capture dialog's choices: the remembered setup, else the Elgato.
    fn dialog_defaults(&mut self) {
        let d = &mut self.capture;
        let Some((video, audio)) = d.devices.clone() else { return };
        let saved = self.settings.capture.clone().unwrap_or_default();
        let pick = |list: &[String], want: &str, fallback: &dyn Fn(&String) -> bool| {
            list.iter().find(|n| !want.is_empty() && *n == want).or_else(|| list.iter().find(|n| fallback(n))).cloned()
        };
        d.video = pick(&video, &saved.video, &|n| n.contains("4K X") || n.contains("Elgato"))
            .or_else(|| video.first().cloned())
            .unwrap_or_default();
        let base = d.video.clone();
        d.audio = pick(&audio, saved.audio.as_deref().unwrap_or(""), &|n| !base.is_empty() && n.contains(&base));
        d.fps = if saved.fps > 0.0 { saved.fps } else { 60.0 };
    }

    /// Collects background results and watches the recorder.
    fn poll_jobs(&mut self) {
        while let Ok((text, error)) = self.notices.1.try_recv() {
            self.notify(text, error);
        }
        if let Some(rx) = &self.capture.devices_job
            && let Ok(result) = rx.try_recv()
        {
            self.capture.devices_job = None;
            match result {
                Ok(lists) => {
                    let card = lists.0.iter().find(|n| is_capture_card(n)).cloned();
                    self.capture.devices = Some(lists);
                    self.dialog_defaults();
                    if std::mem::take(&mut self.auto_pick)
                        && self.source.is_none()
                        && let Some(name) = card
                    {
                        self.start_capture_by_name(&name);
                    }
                }
                Err(e) => self.capture.error = format!("{e:#}"),
            }
        }
        if let Some(rx) = &self.encoders_job
            && let Ok(list) = rx.try_recv()
        {
            self.encoders = Some(list);
            self.encoders_job = None;
        }
        if let Some(rec) = &mut self.recorder
            && let Err(e) = rec.check()
        {
            if let Some(dec) = &self.decoder {
                dec.tap.lock().unwrap().take();
            }
            self.recorder = None;
            self.notify(format!("{e:#}"), true);
        }
    }

    fn pick_file(&mut self) {
        let mut dialog = rfd::FileDialog::new()
            .add_filter("Video", &["mp4", "mkv", "mov", "webm", "avi", "ts", "m2ts", "mts", "flv", "wmv"])
            .add_filter("All files", &["*"]);
        if let Some(dir) = &self.settings.last_dir {
            dialog = dialog.set_directory(dir);
        }
        if let Some(path) = dialog.pick_file() {
            self.open(&path);
        }
    }

    fn open_capture_dialog(&mut self) {
        self.capture.open = true;
        self.capture.error.clear();
        if self.capture.devices.is_none() {
            self.load_devices();
        } else {
            self.dialog_defaults();
        }
    }

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        egui::Panel::top("top").show(ui, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.heading(RichText::new("display-probe").color(theme::ORANGE));
                ui.separator();
                if ui.button("Open video…").clicked() {
                    self.pick_file();
                }
                self.device_menu(ui);
                let label = if self.projector.is_some() { "Projector (on)" } else { "Projector" };
                ui.menu_button(label, |ui| {
                    ui.label(RichText::new("Fullscreen projector on…").weak());
                    for m in monitors::list() {
                        let on = self.projector.as_ref().is_some_and(|p| p.index == m.index);
                        if ui.selectable_label(on, m.label()).clicked() {
                            self.projector = Some(m);
                            ui.close();
                        }
                    }
                    if self.projector.is_some() {
                        ui.separator();
                        if ui.button("Close projector (Esc)").clicked() {
                            self.projector = None;
                            ui.close();
                        }
                    }
                });
                ui.separator();
                if ui
                    .add_enabled(self.current.is_some(), egui::Button::new("Screenshot"))
                    .on_hover_text("Ctrl+S")
                    .clicked()
                {
                    self.screenshot();
                }
                if let Some(rec) = &self.recorder {
                    let text = format!("Stop recording {}", clock_text(rec.started.elapsed().as_secs_f64()));
                    if ui.button(RichText::new(text).color(theme::RED).strong()).on_hover_text("Ctrl+R").clicked() {
                        self.stop_recording();
                    }
                } else if ui
                    .add_enabled(self.live() && self.decoder.is_some(), egui::Button::new("Record"))
                    .on_hover_text("Ctrl+R · records the capture card to a video file")
                    .clicked()
                {
                    self.start_recording();
                }
                if ui.button("Settings…").clicked() {
                    self.settings_open = true;
                    self.outputs = audio::output_devices();
                }
                if let Some(src) = &self.source {
                    ui.separator();
                    if !src.live() {
                        ui.label(RichText::new(src.title()).strong());
                    }
                    let i = &src.info;
                    let hdr = match i.transfer {
                        Transfer::Sdr => "",
                        Transfer::Pq => " · HDR10 (PQ)",
                        Transfer::Hlg => " · HLG",
                    };
                    ui.label(format!(
                        "{}×{} · {:.3} fps · {}{}{}",
                        i.width,
                        i.height,
                        i.fps,
                        i.codec,
                        if i.ten_bit { " · 10-bit" } else { "" },
                        hdr
                    ));
                }
            });
            ui.add_space(2.0);
        });
    }

    /// Capture device switcher: picking one starts it with its remembered mode.
    fn device_menu(&mut self, ui: &mut egui::Ui) {
        let current = match self.source.as_ref().map(|s| &s.input) {
            Some(Input::Capture(c)) => c.video.clone(),
            _ => "Capture device".into(),
        };
        let mut start = None;
        let mut dialog = false;
        let mut refresh = false;
        egui::ComboBox::from_id_salt("device").selected_text(current.as_str()).width(150.0).show_ui(ui, |ui| {
            match &self.capture.devices {
                Some((videos, _)) if !videos.is_empty() => {
                    for v in videos {
                        if ui.selectable_label(*v == current, v).clicked() {
                            start = Some(v.clone());
                        }
                    }
                }
                Some(_) => {
                    ui.weak("No capture devices found");
                }
                None => {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label("Looking for devices…");
                    });
                }
            }
            ui.separator();
            refresh = ui.selectable_label(false, "Refresh list").clicked();
            dialog = ui.selectable_label(false, "Mode and audio…").clicked();
        });
        if let Some(name) = start {
            self.start_capture_by_name(&name);
        }
        if refresh {
            self.capture.devices = None;
            self.load_devices();
        }
        if dialog {
            self.open_capture_dialog();
        }
    }

    fn settings_window(&mut self, ctx: &egui::Context) {
        if !self.settings_open {
            return;
        }
        let mut open = true;
        let mut audio_changed = false;
        let folder_row = |ui: &mut egui::Ui, folder: &mut PathBuf| {
            ui.add(egui::Label::new(folder.display().to_string()).truncate())
                .on_hover_text(folder.display().to_string());
            ui.horizontal(|ui| {
                if ui.button("Browse…").clicked()
                    && let Some(dir) = rfd::FileDialog::new().set_directory(&*folder).pick_folder()
                {
                    *folder = dir;
                }
                if ui.button("Open folder").clicked() {
                    let _ = std::fs::create_dir_all(&*folder);
                    let _ = std::process::Command::new("explorer").arg(&*folder).spawn();
                }
            });
        };
        egui::Window::new("Settings").open(&mut open).resizable(false).collapsible(false).default_width(460.0).show(
            ctx,
            |ui| {
                let s = &mut self.settings;
                ui.heading("General");
                ui.checkbox(&mut s.auto_start, "Start the last capture device when display-probe opens");

                ui.add_space(10.0);
                ui.heading("Recording");
                egui::Grid::new("rec").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
                    ui.label("Folder");
                    ui.vertical(|ui| folder_row(ui, &mut s.record_folder));
                    ui.end_row();
                    ui.label("Format");
                    egui::ComboBox::from_id_salt("container").selected_text(s.container.label()).show_ui(ui, |ui| {
                        for c in [Container::Mp4, Container::Mkv] {
                            ui.selectable_value(&mut s.container, c, c.label());
                        }
                    });
                    ui.end_row();
                    ui.label("Encoder");
                    match &self.encoders {
                        Some(list) => {
                            let chosen = if s.encoder.is_empty() || !list.contains(&s.encoder) {
                                list.first().cloned().unwrap_or_else(|| "libx264".into())
                            } else {
                                s.encoder.clone()
                            };
                            egui::ComboBox::from_id_salt("encoder")
                                .selected_text(record::encoder_label(&chosen))
                                .width(240.0)
                                .show_ui(ui, |ui| {
                                    for e in list {
                                        if ui.selectable_label(*e == chosen, record::encoder_label(e)).clicked() {
                                            s.encoder = e.clone();
                                        }
                                    }
                                });
                        }
                        None => {
                            ui.horizontal(|ui| {
                                ui.spinner();
                                ui.label("Testing encoders…");
                            });
                        }
                    }
                    ui.end_row();
                    ui.label("Bitrate");
                    ui.add(egui::Slider::new(&mut s.bitrate_mbps, 5..=150).suffix(" Mbps"))
                        .on_hover_text("About 40 Mbps HEVC suits 4K60 gameplay; raise it for fast motion.");
                    ui.end_row();
                    ui.label("Audio");
                    ui.checkbox(&mut s.record_audio, "Record the capture card's audio");
                    ui.end_row();
                });
                ui.weak("Recordings keep the original picture: picture adjustments apply to the preview, projector and screenshots.");

                ui.add_space(10.0);
                ui.heading("Screenshots");
                egui::Grid::new("shots").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
                    ui.label("Folder");
                    ui.vertical(|ui| folder_row(ui, &mut s.shot_folder));
                    ui.end_row();
                    ui.label("Format");
                    egui::ComboBox::from_id_salt("shotfmt").selected_text(s.shot_format.label()).show_ui(ui, |ui| {
                        for f in [ImageFormat::Png, ImageFormat::Jpeg] {
                            ui.selectable_value(&mut s.shot_format, f, f.label());
                        }
                    });
                    ui.end_row();
                });

                ui.add_space(10.0);
                ui.heading("Audio output");
                let label = s.audio_output.clone().unwrap_or_else(|| "Windows default".into());
                egui::ComboBox::from_id_salt("output").selected_text(label).width(300.0).show_ui(ui, |ui| {
                    audio_changed |= ui.selectable_value(&mut s.audio_output, None, "Windows default").changed();
                    for o in &self.outputs {
                        audio_changed |= ui.selectable_value(&mut s.audio_output, Some(o.clone()), o).changed();
                    }
                });

                ui.add_space(10.0);
                ui.heading("Hotkeys");
                egui::Grid::new("keys").num_columns(2).spacing([16.0, 4.0]).show(ui, |ui| {
                    for (k, what) in [
                        ("Ctrl+S", "Screenshot"),
                        ("Ctrl+R", "Start / stop recording"),
                        ("U", "Upscaler on / off"),
                        ("Space", "Play / pause (files)"),
                        ("Left / Right", "Seek 5 s (files)"),
                        ("F11 / double-click", "Fullscreen preview (video only)"),
                        ("Esc", "Leave fullscreen, then close the projector"),
                    ] {
                        ui.label(RichText::new(k).strong());
                        ui.label(what);
                        ui.end_row();
                    }
                });
            },
        );
        self.settings_open = open;
        if audio_changed {
            self.restart_audio();
        }
    }

    fn side_panel(&mut self, ui: &mut egui::Ui) {
        egui::Panel::right("side").resizable(false).exact_size(290.0).show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.add_space(6.0);
                ui.heading("Upscaling");
                ui.checkbox(&mut self.settings.upscaler, "Upscaler (U)")
                    .on_hover_text("Off shows plain bilinear scaling with no sharpening, for comparison.");
                ui.add_enabled_ui(self.settings.upscaler, |ui| {
                    egui::ComboBox::from_label("Scaler").selected_text(self.settings.scaler.label()).show_ui(
                        ui,
                        |ui| {
                            for s in Scaler::ALL {
                                ui.selectable_value(&mut self.settings.scaler, s, s.label());
                            }
                        },
                    );
                    ui.add(egui::Slider::new(&mut self.settings.sharpen, 0.0..=1.0).text("Sharpen"));
                });
                let file = self.source.as_ref().is_some_and(|s| !s.live());
                if ui
                    .add_enabled(
                        self.source.is_none() || file,
                        egui::Checkbox::new(&mut self.settings.hw_decode, "Hardware decode"),
                    )
                    .on_hover_text("D3D11VA/DXVA2 decoding on the GPU; FFmpeg falls back to software when needed.")
                    .changed()
                    && file
                {
                    let at = self.current.as_ref().map_or(0.0, |f| f.time);
                    self.restart(at);
                }
                if let (Some(src), Some(([w, h], scale))) = (&self.source, self.out_px) {
                    ui.label(format!("{}×{} to {w}×{h} ({scale:.2}×)", src.info.width, src.info.height));
                }

                ui.add_space(12.0);
                ui.heading("Picture");
                egui::ComboBox::from_label("Aspect").selected_text(self.settings.aspect.label()).show_ui(ui, |ui| {
                    for a in Aspect::ALL {
                        ui.selectable_value(&mut self.settings.aspect, a, a.label());
                    }
                });
                let a = &mut self.settings.adjust;
                ui.add(egui::Slider::new(&mut a.brightness, -0.5..=0.5).text("Brightness").fixed_decimals(2));
                ui.add(egui::Slider::new(&mut a.contrast, 0.5..=2.0).text("Contrast").fixed_decimals(2));
                ui.add(egui::Slider::new(&mut a.saturation, 0.0..=2.0).text("Saturation").fixed_decimals(2));
                ui.add(egui::Slider::new(&mut a.gamma, 0.5..=2.0).text("Gamma").fixed_decimals(2));
                ui.add(egui::Slider::new(&mut a.hue, -180.0..=180.0).text("Hue").suffix("°").fixed_decimals(0));
                if ui.add_enabled(!a.is_default(), egui::Button::new("Reset picture")).clicked() {
                    *a = Adjust::default();
                }
                ui.checkbox(&mut self.settings.hdr_fix, "SDR dark levels on HDR screens").on_hover_text(
                    "With Windows HDR on, Windows lifts near-black in normal (SDR) pictures, so dither \
                     and noise in dark scenes show up. This shows them as an SDR monitor would, like \
                     OBS and Elgato Studio do.",
                );
                if self.main_device.as_ref().is_some_and(|d| self.hdr_devices.contains(d)) {
                    ui.weak(if self.settings.hdr_fix {
                        "This screen has Windows HDR on: corrected."
                    } else {
                        "This screen has Windows HDR on."
                    });
                }

                if self.source.as_ref().is_some_and(|s| s.info.transfer != Transfer::Sdr) {
                    ui.add_space(12.0);
                    ui.heading("HDR to SDR");
                    ui.add(
                        egui::Slider::new(&mut self.settings.sdr_white, 80.0..=400.0).suffix(" nits").text("SDR white"),
                    )
                    .on_hover_text("HDR brightness shown as full white. 203 nits is the ITU reference.");
                    ui.add(
                        egui::Slider::new(&mut self.settings.hdr_peak, 400.0..=10000.0)
                            .logarithmic(true)
                            .suffix(" nits")
                            .text("Source peak"),
                    )
                    .on_hover_text("Brightest highlight in the video; it is rolled off smoothly to white.");
                }

                ui.add_space(12.0);
                ui.heading("Audio");
                let mut vol_changed = ui
                    .add(egui::Slider::new(&mut self.settings.volume, 0.0..=1.0).text("Volume").show_value(false))
                    .changed();
                vol_changed |= ui.checkbox(&mut self.settings.muted, "Mute").changed();
                if vol_changed && let Some(a) = &self.audio {
                    a.shared.set_volume(self.volume());
                }
                if let Some(a) = &self.audio {
                    ui.label(RichText::new(&a.device_name).weak());
                    if self.live() {
                        ui.label(format!("Audio buffer: {:.0} ms", a.shared.queued_ms()));
                    }
                } else if !self.audio_note.is_empty() {
                    ui.colored_label(theme::YELLOW, &self.audio_note);
                } else if self.source.is_some() {
                    ui.weak("No audio track");
                }

                ui.add_space(12.0);
                ui.heading("GPU");
                ui.label(RichText::new(&self.gpu_name).strong());
                ui.label(RichText::new(&self.gpu_detail).color(theme::BLUE));

                ui.add_space(12.0);
                ui.heading("Playback");
                let target = self.source.as_ref().map_or(0.0, |s| s.info.fps);
                let running = self.playing && !self.need_first;
                let colour = if !running || self.stats.shown_fps >= target * 0.97 {
                    theme::GREEN
                } else if self.stats.shown_fps >= target * 0.8 {
                    theme::YELLOW
                } else {
                    theme::RED
                };
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!("{:.1}", if running { self.stats.shown_fps } else { 0.0 }))
                            .font(egui::FontId::new(34.0, theme::display_font()))
                            .color(colour),
                    );
                    ui.label(format!("fps shown\n(source {target:.3})"));
                });
                let overflow = self.decoder.as_ref().map_or(0, |d| d.overflow.load(Ordering::Relaxed));
                ui.label(format!("Frames skipped: {}", self.stats.dropped + overflow));

                if !self.status.is_empty() {
                    ui.add_space(12.0);
                    ui.colored_label(theme::RED, &self.status);
                }
                ui.add_space(12.0);
                ui.weak(
                    "Space: play/pause · U: upscaler on/off\nCtrl+S: screenshot · Ctrl+R: record\nLeft/Right: 5 s · F11 / double-click: fullscreen\nDrop a file to open",
                );
            });
        });
    }

    fn transport(&mut self, ui: &mut egui::Ui) {
        egui::Panel::bottom("transport").show(ui, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if self.live() {
                    if ui.button("Stop preview").on_hover_text("Closes the capture card (not a recording)").clicked() {
                        self.close();
                        self.status = String::new();
                    }
                    // Green: live preview only. Red is kept for recording.
                    let (dot, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                    ui.painter().circle_filled(dot.center(), 5.0, theme::GREEN);
                    ui.label(RichText::new("LIVE PREVIEW").color(theme::GREEN).strong());
                    let t = self.current.as_ref().map_or(0.0, |f| f.time);
                    ui.label(clock_text(t));
                    if let Some(rec) = &self.recorder {
                        ui.separator();
                        let (dot, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                        // Blinks once a second.
                        if rec.started.elapsed().as_millis() % 1000 < 600 {
                            ui.painter().circle_filled(dot.center(), 5.0, theme::RED);
                        }
                        ui.label(RichText::new("REC").color(theme::RED).strong());
                        ui.label(clock_text(rec.started.elapsed().as_secs_f64()));
                        let lost = rec.dropped.load(Ordering::Relaxed);
                        if lost > 0 {
                            ui.colored_label(theme::YELLOW, format!("{lost} frames not recorded"));
                        }
                        ui.weak(rec.path.display().to_string());
                    }
                    return;
                }
                let label = if self.playing { "⏸ Pause" } else { "▶ Play" };
                if ui.add_enabled(self.source.is_some(), egui::Button::new(label)).clicked() {
                    self.toggle_play();
                }
                let duration = self.duration();
                let shown = self.current.as_ref().map_or(0.0, |f| f.time);
                ui.label(format!("{} / {}", clock_text(self.scrub.unwrap_or(shown)), clock_text(duration)));
                ui.spacing_mut().slider_width = (ui.available_width() - 16.0).max(80.0);
                let mut pos = self.scrub.unwrap_or(shown);
                let resp = ui.add_enabled(
                    duration > 0.0,
                    egui::Slider::new(&mut pos, 0.0..=duration.max(0.001)).show_value(false),
                );
                if resp.dragged() {
                    self.scrub = Some(pos);
                }
                if resp.drag_stopped() || (resp.changed() && !resp.dragged()) {
                    self.scrub = None;
                    self.seek(pos);
                }
            });
            ui.add_space(4.0);
        });
    }

    fn capture_window(&mut self, ctx: &egui::Context) {
        let d = &mut self.capture;
        if !d.open {
            return;
        }
        if !d.video.is_empty() && d.modes_for != d.video && d.modes_job.is_none() {
            let (tx, rx) = channel();
            let name = d.video.clone();
            std::thread::spawn(move || {
                let _ = tx.send(video::list_modes(&name));
            });
            d.modes_for = d.video.clone();
            d.modes.clear();
            d.modes_job = Some(rx);
        }
        if let Some(rx) = &d.modes_job
            && let Ok(result) = rx.try_recv()
        {
            d.modes_job = None;
            match result {
                Ok(modes) => {
                    let saved = self.settings.capture.clone().unwrap_or_default();
                    d.mode = modes
                        .iter()
                        .position(|m| m.width == saved.width && m.height == saved.height)
                        .or_else(|| modes.iter().position(|m| m.width == 3840 && m.height == 2160))
                        .unwrap_or(0);
                    if let Some(m) = modes.get(d.mode) {
                        let rates = m.rates();
                        if !rates.iter().any(|r| (r - d.fps).abs() < 0.01) {
                            d.fps = rates.iter().copied().find(|&r| r <= 60.0).unwrap_or(rates[0]);
                        }
                    }
                    if modes.is_empty() {
                        d.error = "This device lists no NV12 modes (it may be in use by another app).".into();
                    }
                    d.modes = modes;
                }
                Err(e) => d.error = format!("{e:#}"),
            }
        }

        let mut open = d.open;
        let mut start = None;
        egui::Window::new("Capture card").open(&mut open).resizable(false).collapsible(false).show(ctx, |ui| {
            let Some((videos, audios)) = d.devices.clone() else {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label("Looking for capture devices…");
                });
                if !d.error.is_empty() {
                    ui.colored_label(theme::RED, &d.error);
                }
                return;
            };
            egui::Grid::new("capture").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
                ui.label("Video");
                egui::ComboBox::from_id_salt("cap-video").width(300.0).selected_text(d.video.as_str()).show_ui(
                    ui,
                    |ui| {
                        for v in &videos {
                            ui.selectable_value(&mut d.video, v.clone(), v);
                        }
                    },
                );
                ui.end_row();

                ui.label("Mode");
                if d.modes_job.is_some() {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label("Reading modes…");
                    });
                } else if let Some(m) = d.modes.get(d.mode).cloned() {
                    ui.horizontal(|ui| {
                        egui::ComboBox::from_id_salt("cap-mode")
                            .selected_text(format!("{}×{}", m.width, m.height))
                            .show_ui(ui, |ui| {
                                for (i, m) in d.modes.iter().enumerate() {
                                    ui.selectable_value(&mut d.mode, i, format!("{}×{}", m.width, m.height));
                                }
                            });
                        let m = &d.modes[d.mode];
                        let rates = m.rates();
                        if !rates.iter().any(|r| (r - d.fps).abs() < 0.01) {
                            d.fps = rates.iter().copied().find(|&r| r <= 60.0).unwrap_or(rates[0]);
                        }
                        egui::ComboBox::from_id_salt("cap-fps").selected_text(format!("{} fps", d.fps)).show_ui(
                            ui,
                            |ui| {
                                for r in rates {
                                    ui.selectable_value(&mut d.fps, r, format!("{r} fps"));
                                }
                            },
                        );
                    });
                } else {
                    ui.weak("No modes");
                }
                ui.end_row();

                ui.label("Audio");
                egui::ComboBox::from_id_salt("cap-audio")
                    .width(300.0)
                    .selected_text(d.audio.as_deref().unwrap_or("None"))
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut d.audio, None, "None");
                        for a in &audios {
                            ui.selectable_value(&mut d.audio, Some(a.clone()), a);
                        }
                    });
                ui.end_row();
            });
            if !d.error.is_empty() {
                ui.colored_label(theme::RED, &d.error);
            }
            ui.add_space(6.0);
            ui.weak("NV12 only for now: HDR (P010) capture needs a newer FFmpeg than DirectShow offers here.");
            ui.add_space(6.0);
            let ready = d.modes.get(d.mode).is_some() && d.modes_job.is_none();
            if ui.add_enabled(ready, egui::Button::new(RichText::new("Show preview").strong())).clicked() {
                let m = &d.modes[d.mode];
                start = Some(CaptureConfig {
                    video: d.video.clone(),
                    audio: d.audio.clone(),
                    width: m.width,
                    height: m.height,
                    fps: d.fps,
                });
            }
        });
        d.open = open;
        if let Some(cfg) = start {
            self.capture.open = false;
            self.open_capture(cfg);
        }
    }

    fn keys(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        let (space, left, right) = ctx.input(|i| {
            (i.key_pressed(egui::Key::Space), i.key_pressed(egui::Key::ArrowLeft), i.key_pressed(egui::Key::ArrowRight))
        });
        if space {
            self.toggle_play();
        }
        if ctx.input(|i| i.key_pressed(egui::Key::U) && i.modifiers.is_none()) {
            self.settings.upscaler = !self.settings.upscaler;
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::CTRL, egui::Key::S)) {
            self.screenshot();
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::CTRL, egui::Key::R)) {
            self.toggle_recording();
        }
        if ctx.input(|i| i.key_pressed(egui::Key::F11)) {
            ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(!Self::fullscreen(ctx)));
        }
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            // Esc leaves fullscreen first, then closes the projector.
            if Self::fullscreen(ctx) {
                ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(false));
            } else {
                self.projector = None;
            }
        }
        let here = self.current.as_ref().map_or(0.0, |f| f.time);
        if left {
            self.seek(here - 5.0);
        }
        if right {
            self.seek(here + 5.0);
        }
        let dropped = ctx
            .input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).find(|p| !p.as_os_str().is_empty()));
        if let Some(path) = dropped {
            self.open(&path);
        }
    }

    /// eframe restores the last window geometry, including a degenerate one saved
    /// while the window was minimised. Below the minimum size, start over at the default.
    fn fix_restored_window(&mut self, ctx: &egui::Context) {
        if self.window_checked {
            return;
        }
        let Some(inner) = ctx.input(|i| i.viewport().inner_rect) else { return };
        self.window_checked = true;
        if inner.width() < MIN_WINDOW_SIZE[0] || inner.height() < MIN_WINDOW_SIZE[1] {
            ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(WINDOW_SIZE.into()));
            ctx.send_viewport_cmd(egui::ViewportCommand::OuterPosition(egui::pos2(80.0, 80.0)));
        }
    }

    /// Draws the current frame letterboxed into `ui`'s area for `output`; returns
    /// the picture size in physical pixels.
    fn picture(&self, ui: &mut egui::Ui, output: gpu::Output) -> Option<([u32; 2], f32)> {
        let ppp = ui.ctx().pixels_per_point();
        let area = ui.max_rect();
        let Some((rect, px, crop)) = self.picture_rect(area, ppp) else {
            if output == gpu::Output::Preview {
                ui.centered_and_justified(|ui| {
                    ui.label(RichText::new("No video").font(egui::FontId::new(28.0, theme::display_font())).weak());
                });
            }
            return None;
        };
        if let (Some(frame), Some(src)) = (&self.current, &self.source) {
            ui.painter().add(eframe::egui_wgpu::Callback::new_paint_callback(
                rect,
                gpu::Draw {
                    output,
                    frame: frame.clone(),
                    frame_id: self.frame_id,
                    dst_size: [px[0] as f32, px[1] as f32],
                    scaler: if self.settings.upscaler { self.settings.scaler } else { Scaler::Bilinear },
                    sharpen: if self.settings.upscaler { self.settings.sharpen } else { 0.0 },
                    colour: self.colour(src),
                    crop,
                    adjust: self.settings.adjust,
                    sdr_on_hdr: self.on_hdr_display(output),
                },
            ));
        } else if self.need_first {
            ui.put(rect, egui::Spinner::new().size(32.0));
        }
        // Scale of the visible part (Fill and 1:1 crop the source).
        Some((px, px[0] as f32 / crop[2]))
    }

    /// The projector: a borderless fullscreen window on the chosen monitor that
    /// shows only the video, scaled to that monitor's own resolution. Esc, a
    /// double-click or closing it from the menu ends it.
    fn projector_window(&mut self, ctx: &egui::Context) {
        let Some(monitor) = self.projector.clone() else { return };
        let builder = egui::ViewportBuilder::default()
            .with_title(format!("display-probe projector · {}", monitor.name))
            .with_decorations(false)
            // Borderless fullscreen on that monitor sizes the window to it (no
            // explicit size: egui sizes are in points, which differ per display).
            .with_monitor(monitor.index);
        let close = ctx.show_viewport_immediate(egui::ViewportId::from_hash_of("projector"), builder, |ui, _| {
            let mut close = ui.ctx().input(|i| i.viewport().close_requested() || i.key_pressed(egui::Key::Escape));
            egui::CentralPanel::default().frame(egui::Frame::NONE.fill(Color32::BLACK)).show(ui, |ui| {
                self.picture(ui, gpu::Output::Projector);
                let response = ui.interact(ui.max_rect(), ui.id().with("projector"), egui::Sense::click());
                if response.hovered() {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::None);
                }
                close |= response.double_clicked();
            });
            if self.playing || self.live() {
                ui.ctx().request_repaint();
            }
            close
        });
        if close {
            self.projector = None;
        }
    }

    /// Picture rectangle for the aspect mode, snapped to whole physical pixels,
    /// with its size in pixels and the part of the source it shows.
    fn picture_rect(&self, area: egui::Rect, ppp: f32) -> Option<(egui::Rect, [u32; 2], [f32; 4])> {
        let src = self.source.as_ref()?;
        let area_px = [area.min.x * ppp, area.min.y * ppp, area.width() * ppp, area.height() * ppp];
        let ([x, y, w, h], crop) =
            picture::layout(self.settings.aspect, area_px, [src.info.width as f32, src.info.height as f32]);
        let rect = egui::Rect::from_min_size(egui::pos2(x / ppp, y / ppp), egui::vec2(w / ppp, h / ppp));
        Some((rect, [w as u32, h as u32], crop))
    }

    /// The latest notice, over the bottom-left of the video for a few seconds.
    fn toast(&self, ui: &egui::Ui) {
        let Some((text, error, at)) = &self.notice else { return };
        if at.elapsed() > Duration::from_secs(6) {
            return;
        }
        let area = ui.max_rect();
        let colour = if *error { theme::RED } else { Color32::from_gray(235) };
        let galley = ui.painter().layout(
            text.clone(),
            egui::FontId::proportional(14.0),
            colour,
            (area.width() - 48.0).max(100.0),
        );
        let pos = area.left_bottom() + egui::vec2(20.0, -20.0 - galley.size().y);
        let bg = egui::Rect::from_min_size(pos, galley.size()).expand(8.0);
        ui.painter().rect_filled(bg, 6.0, Color32::from_black_alpha(210));
        ui.painter().galley(pos, galley, colour);
        ui.ctx().request_repaint_after(Duration::from_millis(500));
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let ctx = &ctx;
        self.fix_restored_window(ctx);
        self.check_displays(ctx);
        self.poll_jobs();
        self.keys(ctx);
        self.advance();
        // Fullscreen shows only the video, like OBS's fullscreen preview.
        if !Self::fullscreen(ctx) {
            self.top_bar(ui);
            self.transport(ui);
            self.side_panel(ui);
        }
        self.capture_window(ctx);
        self.settings_window(ctx);

        egui::CentralPanel::default().frame(egui::Frame::NONE.fill(Color32::BLACK)).show(ui, |ui| {
            self.out_px = self.picture(ui, gpu::Output::Preview);
            let area = ui.max_rect();
            if ui.interact(area, ui.id().with("video"), egui::Sense::click()).double_clicked() {
                let full = ctx.input(|i| i.viewport().fullscreen.unwrap_or(false));
                ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(!full));
            }
            self.toast(ui);
        });
        self.projector_window(ctx);

        if self.playing
            || self.need_first
            || self.recorder.is_some()
            || self.encoders_job.is_some()
            || self.capture.devices_job.is_some()
            || self.capture.modes_job.is_some()
        {
            ctx.request_repaint();
        }
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, eframe::APP_KEY, &self.settings);
    }
}

/// Capture cards by name, so a first run does not start a webcam or a virtual camera.
fn is_capture_card(name: &str) -> bool {
    let n = name.to_lowercase();
    [
        "elgato",
        "avermedia",
        "live gamer",
        "cam link",
        "hd60",
        "4k60",
        "4k x",
        "4k s",
        "capture",
        "magewell",
        "usb video",
    ]
    .iter()
    .any(|k| n.contains(k))
        && !n.contains("virtual")
}

/// The device's largest mode at 60 fps or less (4K60 if the modes cannot be read).
fn best_mode(name: &str) -> (u32, u32, f64) {
    let modes = video::list_modes(name).unwrap_or_default();
    modes
        .iter()
        .filter_map(|m| m.rates().into_iter().find(|&r| r <= 60.0).map(|r| (m.width, m.height, r)))
        .max_by(|a, b| (a.0 * a.1).cmp(&(b.0 * b.1)).then(a.2.total_cmp(&b.2)))
        .unwrap_or((3840, 2160, 60.0))
}

fn clock_text(t: f64) -> String {
    let t = t.max(0.0) as u64;
    if t >= 3600 {
        format!("{}:{:02}:{:02}", t / 3600, t / 60 % 60, t % 60)
    } else {
        format!("{}:{:02}", t / 60, t % 60)
    }
}
