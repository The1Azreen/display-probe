//! Recording and screenshots.
//!
//! A capture card can only be opened once, so the recorder does not open the
//! video again: the decoder hands it every frame it reads (see `video::Tap`), and
//! a second FFmpeg encodes them on the GPU (AMF, NVENC or Quick Sync) together
//! with the capture's audio input, which Windows lets several apps share. Both
//! are stamped with the wall clock, so they stay in sync.

use crate::gpu::Colour;
use crate::picture::{self, Adjust};
use crate::video::{Frame, Tap, command};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::sync::atomic::AtomicU64;
use std::sync::mpsc::{Receiver, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Container {
    Mp4,
    Mkv,
}

impl Container {
    pub fn ext(self) -> &'static str {
        match self {
            Container::Mp4 => "mp4",
            Container::Mkv => "mkv",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Container::Mp4 => "MP4",
            Container::Mkv => "MKV (survives a crash)",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ImageFormat {
    Png,
    Jpeg,
}

impl ImageFormat {
    pub fn ext(self) -> &'static str {
        match self {
            ImageFormat::Png => "png",
            ImageFormat::Jpeg => "jpg",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            ImageFormat::Png => "PNG (lossless)",
            ImageFormat::Jpeg => "JPEG",
        }
    }
}

/// Video encoders tried in this order; the first that works is the default.
const ENCODERS: [(&str, &str); 10] = [
    ("hevc_amf", "HEVC · AMD AMF"),
    ("h264_amf", "H.264 · AMD AMF"),
    ("av1_amf", "AV1 · AMD AMF"),
    ("hevc_nvenc", "HEVC · NVIDIA NVENC"),
    ("h264_nvenc", "H.264 · NVIDIA NVENC"),
    ("av1_nvenc", "AV1 · NVIDIA NVENC"),
    ("hevc_qsv", "HEVC · Intel Quick Sync"),
    ("h264_qsv", "H.264 · Intel Quick Sync"),
    ("av1_qsv", "AV1 · Intel Quick Sync"),
    ("libx264", "H.264 · x264 (CPU)"),
];

pub fn encoder_label(name: &str) -> &str {
    ENCODERS.iter().find(|(n, _)| *n == name).map_or(name, |(_, l)| l)
}

/// Encoders that actually work on this PC (FFmpeg lists every encoder it was
/// built with, including ones for GPUs that are not installed). Takes ~0.5 s.
pub fn working_encoders() -> Vec<String> {
    let handles: Vec<_> = ENCODERS
        .iter()
        .map(|(name, _)| {
            let name = name.to_string();
            std::thread::spawn(move || {
                let ok = command("ffmpeg")
                    .args(["-v", "error", "-nostdin", "-f", "lavfi", "-i", "color=s=640x360:r=30:d=0.1"])
                    .args(["-pix_fmt", "nv12", "-c:v", &name, "-f", "null", "-"])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
                    .is_ok_and(|s| s.success());
                ok.then_some(name)
            })
        })
        .collect();
    handles.into_iter().filter_map(|h| h.join().ok().flatten()).collect()
}

/// Recording settings.
#[derive(Clone, Debug)]
pub struct RecordConfig {
    pub folder: PathBuf,
    pub container: Container,
    pub encoder: String,
    pub bitrate_mbps: u32,
    /// DirectShow audio input recorded alongside (the capture's own).
    pub audio: Option<String>,
}

pub struct Recorder {
    child: Child,
    /// FFmpeg's error output, read as it arrives so the pipe never fills.
    errors: Arc<Mutex<String>>,
    writer: Option<JoinHandle<()>>,
    pub path: PathBuf,
    pub started: Instant,
    /// Frames the encoder could not keep up with.
    pub dropped: Arc<AtomicU64>,
}

impl Recorder {
    /// Starts recording `width`x`height` NV12 frames at `fps`; returns the tap to
    /// hand to the decoder.
    pub fn start(cfg: &RecordConfig, width: u32, height: u32, fps: f64) -> Result<(Self, Tap)> {
        std::fs::create_dir_all(&cfg.folder)
            .with_context(|| format!("cannot create the recordings folder {}", cfg.folder.display()))?;
        let path = unique_path(&cfg.folder, "display-probe", cfg.container.ext());
        let rate = format!("{fps}");
        let bitrate = format!("{}M", cfg.bitrate_mbps);
        let mut cmd = command("ffmpeg");
        cmd.args(["-v", "error", "-y"])
            // Video: the decoder's raw frames on stdin, timed as they arrive.
            .args(["-f", "rawvideo", "-pix_fmt", "nv12", "-video_size", &format!("{width}x{height}")])
            .args(["-framerate", &rate, "-use_wallclock_as_timestamps", "1", "-thread_queue_size", "64"])
            .args(["-i", "pipe:0"]);
        if let Some(audio) = &cfg.audio {
            cmd.args(["-f", "dshow", "-audio_buffer_size", "20", "-use_wallclock_as_timestamps", "1"])
                .args(["-thread_queue_size", "1024", "-i"])
                .arg(format!("audio={audio}"))
                .args(["-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k", "-shortest"]);
        }
        cmd.args(["-fps_mode", "cfr", "-r", &rate, "-c:v", &cfg.encoder])
            .args(["-b:v", &bitrate, "-maxrate", &bitrate, "-bufsize", &format!("{}M", cfg.bitrate_mbps * 2)])
            .args(["-g", &format!("{}", (fps * 2.0).round() as u32)])
            // Tag the frames as BT.709 limited range. (The -color_* output options
            // make FFmpeg convert every frame on the CPU: 23 fps instead of 70+ at 4K.)
            .args(["-vf", "setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709"]);
        match cfg.encoder.as_str() {
            "libx264" => {
                cmd.args(["-preset", "veryfast"]);
            }
            e if e.ends_with("_amf") => {
                cmd.args(["-quality", "balanced"]);
            }
            e if e.ends_with("_nvenc") => {
                cmd.args(["-preset", "p4"]);
            }
            _ => {}
        }
        if cfg.container == Container::Mp4 {
            cmd.args(["-movflags", "+faststart"]);
        }
        cmd.arg(&path).stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::piped());
        let mut child = cmd.spawn().context("failed to run ffmpeg for recording")?;
        let mut stdin = child.stdin.take().context("ffmpeg has no stdin")?;
        let errors = Arc::new(Mutex::new(String::new()));
        if let Some(mut stderr) = child.stderr.take() {
            let errors = errors.clone();
            std::thread::spawn(move || {
                use std::io::Read;
                let mut buf = [0u8; 1024];
                while let Ok(n) = stderr.read(&mut buf) {
                    if n == 0 {
                        break;
                    }
                    let mut e = errors.lock().unwrap();
                    e.push_str(&String::from_utf8_lossy(&buf[..n]));
                    if e.len() > 4096 {
                        let cut = e.len() - 2048;
                        let cut = (cut..e.len()).find(|&i| e.is_char_boundary(i)).unwrap_or(cut);
                        e.drain(..cut);
                    }
                }
            });
        }

        let (tx, rx): (_, Receiver<Arc<Frame>>) = sync_channel(8);
        let writer = std::thread::spawn(move || {
            for frame in rx {
                if stdin.write_all(&frame.data).is_err() {
                    break;
                }
            }
            // Dropping stdin ends the video input; -shortest then ends the file.
        });
        let dropped = Arc::new(AtomicU64::new(0));
        let tap = Tap { frames: tx, dropped: dropped.clone(), count_from: Instant::now() + Duration::from_secs(1) };
        Ok((Self { child, errors, writer: Some(writer), path, started: Instant::now(), dropped }, tap))
    }

    /// Still running (FFmpeg has not failed).
    pub fn check(&mut self) -> Result<()> {
        if let Ok(Some(status)) = self.child.try_wait() {
            std::thread::sleep(Duration::from_millis(50));
            let err = self.errors.lock().unwrap().trim().to_string();
            bail!("recording stopped ({status}): {err}");
        }
        Ok(())
    }

    /// Finishes the file. The decoder's tap must already be removed, so the
    /// writer sees the end of the frames.
    pub fn finish(mut self) -> Result<PathBuf> {
        if let Some(w) = self.writer.take() {
            let _ = w.join();
        }
        // FFmpeg writes the file's index after its inputs end.
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(20)),
                _ => {
                    let _ = self.child.kill();
                    let _ = self.child.wait();
                    bail!("FFmpeg did not finish {}; the file may be incomplete", self.path.display());
                }
            }
        }
        Ok(self.path.clone())
    }
}

/// Saves `frame` as it is shown (colour conversion, HDR tone mapping and
/// picture adjustments, at the source resolution). Run it off the UI thread.
pub fn screenshot(
    frame: &Frame,
    colour: &Colour,
    adjust: &Adjust,
    folder: &Path,
    format: ImageFormat,
) -> Result<PathBuf> {
    std::fs::create_dir_all(folder)
        .with_context(|| format!("cannot create the screenshots folder {}", folder.display()))?;
    let rgb = picture::to_rgb(frame, colour, adjust);
    let path = unique_path(folder, "display-probe", format.ext());
    let mut cmd = command("ffmpeg");
    cmd.args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24"]).args([
        "-video_size",
        &format!("{}x{}", frame.width, frame.height),
        "-i",
        "pipe:0",
        "-frames:v",
        "1",
    ]);
    if format == ImageFormat::Jpeg {
        cmd.args(["-q:v", "2"]);
    }
    let mut child = cmd
        .arg(&path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .context("failed to run ffmpeg")?;
    let mut stdin = child.stdin.take().context("ffmpeg has no stdin")?;
    stdin.write_all(&rgb).context("ffmpeg stopped while saving the screenshot")?;
    drop(stdin);
    if !child.wait()?.success() {
        bail!("ffmpeg could not save {}", path.display());
    }
    Ok(path)
}

/// `<folder>\<stem> 2026-11-29 19-45-12.<ext>`, with a counter if that exists.
fn unique_path(folder: &Path, stem: &str, ext: &str) -> PathBuf {
    let base = format!("{stem} {}", timestamp());
    let mut path = folder.join(format!("{base}.{ext}"));
    let mut n = 2;
    while path.exists() {
        path = folder.join(format!("{base} ({n}).{ext}"));
        n += 1;
    }
    path
}

#[cfg(windows)]
fn timestamp() -> String {
    // SAFETY: GetLocalTime only writes the struct it is given.
    let t = unsafe {
        let mut t = std::mem::zeroed();
        windows_sys::Win32::System::SystemInformation::GetLocalTime(&mut t);
        t
    };
    format!("{}-{:02}-{:02} {:02}-{:02}-{:02}", t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond)
}

#[cfg(not(windows))]
fn timestamp() -> String {
    let s = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    s.to_string()
}

/// `%USERPROFILE%\<sub>\display-probe`, e.g. Videos or Pictures.
pub fn default_folder(sub: &str) -> PathBuf {
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")).unwrap_or_default();
    PathBuf::from(home).join(sub).join("display-probe")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Records two seconds of synthetic frames through the first working encoder
    /// when `DP_TEST_RECORD` is set (it needs FFmpeg and takes a few seconds).
    #[test]
    fn records_synthetic_frames() {
        if std::env::var_os("DP_TEST_RECORD").is_none() {
            return;
        }
        let encoder = working_encoders().into_iter().next().expect("an encoder");
        let folder = std::env::temp_dir().join("display-probe-test");
        let cfg =
            RecordConfig { folder: folder.clone(), container: Container::Mp4, encoder, bitrate_mbps: 10, audio: None };
        let (w, h) = (640, 360);
        let (rec, tap) = Recorder::start(&cfg, w, h, 30.0).expect("start");
        for i in 0..60u32 {
            let mut data = vec![(i * 4) as u8; Frame::byte_len(w, h, false)];
            data[(w * h) as usize..].fill(128);
            let frame = Arc::new(Frame { time: 0.0, width: w, height: h, deep: false, data });
            tap.frames.send(frame).unwrap();
            std::thread::sleep(Duration::from_millis(33));
        }
        drop(tap);
        let path = rec.finish().expect("finish");
        let out = command("ffprobe")
            .args(["-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0"])
            .arg(&path)
            .output()
            .unwrap();
        let secs: f64 = String::from_utf8_lossy(&out.stdout).trim().parse().unwrap();
        assert!((1.5..2.6).contains(&secs), "{secs}");
        let _ = std::fs::remove_file(path);
    }

    /// How fast the recorder takes 4K frames (`DP_TEST_RECORD`); prints fps.
    #[test]
    fn recorder_4k_throughput() {
        if std::env::var_os("DP_TEST_RECORD").is_none() {
            return;
        }
        let (w, h) = (3840, 2160);
        let cfg = RecordConfig {
            folder: std::env::temp_dir().join("display-probe-test"),
            container: Container::Mkv,
            encoder: std::env::var("DP_TEST_ENCODER").unwrap_or_else(|_| "hevc_amf".into()),
            bitrate_mbps: 40,
            audio: None,
        };
        let (rec, tap) = Recorder::start(&cfg, w, h, 60.0).expect("start");
        let mut data = vec![16u8; Frame::byte_len(w, h, false)];
        data[(w * h) as usize..].fill(128);
        let frame = Arc::new(Frame { time: 0.0, width: w, height: h, deep: false, data });
        let t0 = Instant::now();
        for _ in 0..240 {
            tap.frames.send(frame.clone()).unwrap();
        }
        drop(tap);
        let path = rec.finish().expect("finish");
        eprintln!(
            "240 4K frames in {:.2}s = {:.0} fps",
            t0.elapsed().as_secs_f64(),
            240.0 / t0.elapsed().as_secs_f64()
        );
        let _ = std::fs::remove_file(path);
    }

    /// Records 6 s from the capture card `DP_TEST_CAPTURE` (3840x2160 at 60 fps)
    /// through the decoder's tap, as the app does, and checks nothing is lost.
    #[test]
    fn records_capture_card() {
        use crate::video::{CaptureConfig, Decoder, Input, Source, capture_info};
        use std::sync::atomic::Ordering;
        let Ok(name) = std::env::var("DP_TEST_CAPTURE") else { return };
        let cfg = CaptureConfig { video: name, audio: None, width: 3840, height: 2160, fps: 60.0 };
        let src = Source { info: capture_info(&cfg), input: Input::Capture(cfg) };
        let dec = Decoder::start(&src, 0.0, false).expect("decoder");
        let rc = RecordConfig {
            folder: std::env::temp_dir().join("display-probe-test"),
            container: Container::Mkv,
            encoder: working_encoders().into_iter().next().expect("an encoder"),
            bitrate_mbps: 40,
            audio: None,
        };
        let (rec, tap) = Recorder::start(&rc, 3840, 2160, 60.0).expect("recorder");
        let dropped = rec.dropped.clone();
        *dec.tap.lock().unwrap() = Some(tap);
        let t0 = Instant::now();
        let mut shown = 0;
        while t0.elapsed() < Duration::from_secs(6) {
            match dec.try_next() {
                Ok(Some(_)) => shown += 1,
                Ok(None) => std::thread::sleep(Duration::from_millis(2)),
                Err(()) => panic!("capture ended"),
            }
        }
        dec.tap.lock().unwrap().take();
        let path = rec.finish().expect("finish");
        let lost = dropped.load(Ordering::Relaxed);
        eprintln!("frames shown {shown}, not recorded {lost}, file {}", path.display());
        let _ = std::fs::remove_file(path);
        assert!(lost <= 6, "{lost} frames not recorded");
    }
}
