//! FFmpeg on PATH: probing files, listing capture devices, and decoding to NV12
//! (8-bit) or P010 (10-bit, for HDR) frames on a background thread. The GPU
//! converts YUV to RGB while upscaling.

use anyhow::{Context, Result, bail};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::SyncSender;
use std::sync::mpsc::{Receiver, TryRecvError, TrySendError, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

/// YCbCr -> RGB matrix of the source.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Matrix {
    Bt601,
    Bt709,
    Bt2020,
}

/// Transfer function of the decoded signal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Transfer {
    Sdr,
    Pq,
    Hlg,
}

#[derive(Clone, Debug)]
pub struct VideoInfo {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub duration: Option<f64>,
    pub codec: String,
    pub matrix: Matrix,
    /// Studio ("tv", 16-235) rather than full range.
    pub limited_range: bool,
    pub transfer: Transfer,
    /// Decode as 10-bit P010 rather than 8-bit NV12.
    pub ten_bit: bool,
    pub has_audio: bool,
}

/// A capture device configuration (DirectShow through FFmpeg).
#[derive(Clone, Debug, PartialEq)]
pub struct CaptureConfig {
    pub video: String,
    pub audio: Option<String>,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
}

#[derive(Clone, Debug)]
pub enum Input {
    File(PathBuf),
    Capture(CaptureConfig),
}

/// A video that is open for playback.
pub struct Source {
    pub input: Input,
    pub info: VideoInfo,
}

impl Source {
    pub fn live(&self) -> bool {
        matches!(self.input, Input::Capture(_))
    }
    pub fn title(&self) -> String {
        match &self.input {
            Input::File(p) => p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
            Input::Capture(c) => c.video.clone(),
        }
    }
}

pub fn probe(path: &Path) -> Result<VideoInfo> {
    let out = command("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,pix_fmt,width,height,avg_frame_rate,r_frame_rate,color_space,color_range,color_transfer:format=duration",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(path)
        .output()
        .context("failed to run ffprobe (is FFmpeg installed and on PATH?)")?;
    if !out.status.success() {
        bail!("ffprobe failed: {}", String::from_utf8_lossy(&out.stderr).trim());
    }
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    let field = |key: &str| {
        text.lines()
            .find_map(|l| l.trim().strip_prefix(key).and_then(|r| r.strip_prefix('=')))
            .unwrap_or("unknown")
            .to_string()
    };
    let rate = |s: &str| -> Option<f64> {
        let (n, d) = s.split_once('/').unwrap_or((s, "1"));
        let (n, d) = (n.parse::<f64>().ok()?, d.parse::<f64>().ok()?);
        (n > 0.0 && d > 0.0).then(|| n / d)
    };
    let width: u32 = field("width").parse().context("ffprobe: no video stream")?;
    let height: u32 = field("height").parse().context("ffprobe: no video stream")?;
    let fps = rate(&field("avg_frame_rate")).or_else(|| rate(&field("r_frame_rate"))).unwrap_or(30.0);
    let matrix = match field("color_space").as_str() {
        "bt709" => Matrix::Bt709,
        "bt2020nc" | "bt2020c" => Matrix::Bt2020,
        "smpte170m" | "bt470bg" | "fcc" => Matrix::Bt601,
        _ if height >= 720 => Matrix::Bt709,
        _ => Matrix::Bt601,
    };
    let transfer = match field("color_transfer").as_str() {
        "smpte2084" => Transfer::Pq,
        "arib-std-b67" => Transfer::Hlg,
        _ => Transfer::Sdr,
    };
    let pix_fmt = field("pix_fmt");
    let deep = ["p10", "p12", "p16", "p010", "p016"].iter().any(|d| pix_fmt.contains(d));
    Ok(VideoInfo {
        width,
        height,
        fps,
        duration: field("duration").parse().ok(),
        codec: field("codec_name"),
        matrix,
        limited_range: field("color_range") != "pc",
        transfer,
        ten_bit: deep || transfer != Transfer::Sdr,
        has_audio: has_audio(path),
    })
}

fn has_audio(path: &Path) -> bool {
    command("ffprobe")
        .args(["-v", "error", "-select_streams", "a:0", "-show_entries", "stream=index", "-of", "csv=p=0"])
        .arg(path)
        .output()
        .is_ok_and(|o| !String::from_utf8_lossy(&o.stdout).trim().is_empty())
}

pub fn capture_info(c: &CaptureConfig) -> VideoInfo {
    VideoInfo {
        width: c.width,
        height: c.height,
        fps: c.fps,
        duration: None,
        codec: "nv12 (uncompressed)".into(),
        // The Elgato reports tv-range BT.709 for every NV12 mode.
        matrix: Matrix::Bt709,
        limited_range: true,
        transfer: Transfer::Sdr,
        ten_bit: false,
        has_audio: c.audio.is_some(),
    }
}

/// DirectShow capture devices: (video, audio) names.
pub fn list_devices() -> Result<(Vec<String>, Vec<String>)> {
    let out = command("ffmpeg")
        .args(["-hide_banner", "-f", "dshow", "-list_devices", "true", "-i", "dummy"])
        .output()
        .context("failed to run ffmpeg (is FFmpeg installed and on PATH?)")?;
    let text = String::from_utf8_lossy(&out.stderr);
    let (mut video, mut audio) = (Vec::new(), Vec::new());
    for line in text.lines() {
        let Some(start) = line.find("] \"") else { continue };
        let rest = &line[start + 3..];
        let Some(end) = rest.find('"') else { continue };
        let name = rest[..end].to_string();
        if rest[end..].contains("(video)") {
            video.push(name);
        } else if rest[end..].contains("(audio)") {
            audio.push(name);
        }
    }
    Ok((video, audio))
}

/// One NV12 resolution a device offers, with its frame-rate range.
#[derive(Clone, Debug, PartialEq)]
pub struct Mode {
    pub width: u32,
    pub height: u32,
    pub min_fps: f64,
    pub max_fps: f64,
}

impl Mode {
    /// Common rates inside the range, highest first.
    pub fn rates(&self) -> Vec<f64> {
        let mut r: Vec<f64> = [240.0, 144.0, 120.0, 60.0, 50.0, 30.0]
            .into_iter()
            .filter(|&f| f >= self.min_fps - 0.01 && f <= self.max_fps + 0.01)
            .collect();
        if r.is_empty() {
            r.push(self.max_fps);
        }
        r
    }
}

/// NV12 modes of a video capture device (opens it briefly).
pub fn list_modes(device: &str) -> Result<Vec<Mode>> {
    let out = command("ffmpeg")
        .args(["-hide_banner", "-f", "dshow", "-list_options", "true", "-i"])
        .arg(format!("video={device}"))
        .output()
        .context("failed to run ffmpeg")?;
    let text = String::from_utf8_lossy(&out.stderr);
    let mut modes: Vec<Mode> = Vec::new();
    for line in text.lines().filter(|l| l.contains("pixel_format=nv12")) {
        let num = |key: &str, from: usize| -> Option<(String, usize)> {
            let i = line[from..].find(key)? + from + key.len();
            let end = line[i..].find(' ').map_or(line.len(), |e| i + e);
            Some((line[i..end].to_string(), end))
        };
        let Some((min_s, p)) = num("min s=", 0) else { continue };
        let Some((min_f, p)) = num("fps=", p) else { continue };
        let Some((_, p)) = num("max s=", p) else { continue };
        let Some((max_f, _)) = num("fps=", p) else { continue };
        let Some((w, h)) = min_s.split_once('x') else { continue };
        let (Ok(w), Ok(h), Ok(lo), Ok(hi)) = (w.parse(), h.parse(), min_f.parse(), max_f.parse()) else { continue };
        let m = Mode { width: w, height: h, min_fps: lo, max_fps: hi };
        if !modes.contains(&m) {
            modes.push(m);
        }
    }
    modes.sort_by(|a, b| (b.width * b.height).cmp(&(a.width * a.height)).then(b.max_fps.total_cmp(&a.max_fps)));
    Ok(modes)
}

/// One decoded frame: full-resolution Y plane followed by interleaved
/// half-resolution UV, exactly as FFmpeg's nv12 / p010le rawvideo writes it.
pub struct Frame {
    /// Position in the video in seconds (files), or arrival time since start (live).
    pub time: f64,
    pub width: u32,
    pub height: u32,
    /// 16-bit samples (P010: 10 significant bits in the top of each word).
    pub deep: bool,
    pub data: Vec<u8>,
}

impl Frame {
    pub fn chroma_size(width: u32, height: u32) -> (u32, u32) {
        (width.div_ceil(2), height.div_ceil(2))
    }
    pub fn byte_len(width: u32, height: u32, deep: bool) -> usize {
        let (cw, ch) = Self::chroma_size(width, height);
        (width * height + 2 * cw * ch) as usize * if deep { 2 } else { 1 }
    }
    fn luma_len(&self) -> usize {
        (self.width * self.height) as usize * if self.deep { 2 } else { 1 }
    }
    pub fn luma(&self) -> &[u8] {
        &self.data[..self.luma_len()]
    }
    pub fn chroma(&self) -> &[u8] {
        &self.data[self.luma_len()..]
    }
}

/// Where a recorder receives a copy of every live frame. A frame the recorder is
/// not ready for is dropped (and counted) rather than delaying the preview.
pub struct Tap {
    pub frames: SyncSender<Arc<Frame>>,
    pub dropped: Arc<AtomicU64>,
    /// Frames are counted as dropped from here on; before it the encoder is
    /// still starting, and the recording simply begins a moment later.
    pub count_from: Instant,
}

/// Runs `ffmpeg` and hands frames over a small bounded queue. Files decode a few
/// frames ahead and wait for playback; live sources never wait: when the queue
/// is full the new frame is dropped, so latency cannot build up. Dropping the
/// decoder stops FFmpeg.
pub struct Decoder {
    child: Child,
    frames: Receiver<Arc<Frame>>,
    stop: Arc<AtomicBool>,
    /// Live frames discarded because the player had not taken the previous ones.
    pub overflow: Arc<AtomicU64>,
    /// Set while recording: every frame is also handed to the recorder.
    pub tap: Arc<Mutex<Option<Tap>>>,
    reader: Option<JoinHandle<()>>,
}

impl Decoder {
    pub fn start(src: &Source, start: f64, hwaccel: bool) -> Result<Self> {
        let info = &src.info;
        let mut cmd = command("ffmpeg");
        cmd.args(["-v", "error", "-nostdin"]);
        let live = src.live();
        match &src.input {
            Input::File(path) => {
                if hwaccel {
                    // Hardware decode (D3D11VA/DXVA2 on AMD, Intel and NVIDIA alike); FFmpeg
                    // falls back to software when the GPU cannot decode this stream.
                    cmd.args(["-hwaccel", "auto"]);
                }
                if start > 0.0 {
                    cmd.args(["-ss", &format!("{start:.3}")]);
                }
                cmd.arg("-i").arg(path).args(["-map", "0:v:0", "-an", "-sn"]);
            }
            Input::Capture(c) => {
                cmd.args(["-fflags", "nobuffer", "-flags", "low_delay", "-f", "dshow", "-rtbufsize", "256M"])
                    .args(["-video_size", &format!("{}x{}", c.width, c.height)])
                    .args(["-framerate", &format!("{}", c.fps)])
                    .args(["-pixel_format", "nv12"])
                    .arg("-i")
                    .arg(format!("video={}", c.video))
                    // Every captured frame once, as it arrives: no duplicates to fake a constant rate.
                    .args(["-c:v", "rawvideo", "-fps_mode", "passthrough"]);
            }
        }
        cmd.args(["-pix_fmt", if info.ten_bit { "p010le" } else { "nv12" }, "-f", "rawvideo", "-"])
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let mut child = cmd.spawn().context("failed to run ffmpeg (is FFmpeg installed and on PATH?)")?;
        let mut stdout = child.stdout.take().context("ffmpeg has no stdout")?;

        let (tx, frames) = sync_channel::<Arc<Frame>>(if live { 2 } else { 6 });
        let stop = Arc::new(AtomicBool::new(false));
        let overflow = Arc::new(AtomicU64::new(0));
        let (w, h, fps, deep) = (info.width, info.height, info.fps, info.ten_bit);
        let tap: Arc<Mutex<Option<Tap>>> = Arc::default();
        let (stop2, overflow2, tap2) = (stop.clone(), overflow.clone(), tap.clone());
        let reader = std::thread::spawn(move || {
            let len = Frame::byte_len(w, h, deep);
            let t0 = Instant::now();
            for index in 0u64.. {
                let mut data = vec![0u8; len];
                if stop2.load(Ordering::Relaxed) || stdout.read_exact(&mut data).is_err() {
                    break;
                }
                let time = if live { t0.elapsed().as_secs_f64() } else { start + index as f64 / fps };
                let frame = Arc::new(Frame { time, width: w, height: h, deep, data });
                if let Some(t) = tap2.lock().unwrap().as_ref()
                    && t.frames.try_send(frame.clone()).is_err()
                    && Instant::now() >= t.count_from
                {
                    t.dropped.fetch_add(1, Ordering::Relaxed);
                }
                if live {
                    match tx.try_send(frame) {
                        Ok(()) => {}
                        Err(TrySendError::Full(_)) => {
                            overflow2.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(TrySendError::Disconnected(_)) => break,
                    }
                } else if tx.send(frame).is_err() {
                    break;
                }
            }
        });
        Ok(Self { child, frames, stop, overflow, tap, reader: Some(reader) })
    }

    /// The next decoded frame, if one is ready. `Err` once the stream has ended.
    pub fn try_next(&self) -> Result<Option<Arc<Frame>>, ()> {
        match self.frames.try_recv() {
            Ok(f) => Ok(Some(f)),
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => Err(()),
        }
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.tap.lock().unwrap().take();
        let _ = self.child.kill();
        let _ = self.child.wait();
        // The reader sees EOF (or a closed channel) and exits.
        while self.frames.try_recv().is_ok() {}
        if let Some(r) = self.reader.take() {
            let _ = r.join();
        }
    }
}

/// Builds a command for an FFmpeg tool without flashing a console window from the GUI.
pub fn command(program: &str) -> Command {
    #[allow(unused_mut)]
    let mut cmd = Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Decodes the first frames of `DP_TEST_HDR` (an HDR10 file) when set.
    #[test]
    fn hdr10_file_decodes_as_p010() {
        let Some(path) = std::env::var_os("DP_TEST_HDR") else { return };
        let path = PathBuf::from(path);
        let info = probe(&path).expect("probe");
        assert_eq!(info.transfer, Transfer::Pq);
        assert_eq!(info.matrix, Matrix::Bt2020);
        assert!(info.ten_bit && info.has_audio);
        let src = Source { input: Input::File(path), info };
        let dec = Decoder::start(&src, 0.0, false).expect("start");
        let mut got = 0;
        let t0 = Instant::now();
        while got < 5 && t0.elapsed().as_secs() < 20 {
            if let Ok(Some(f)) = dec.try_next() {
                assert!(f.deep);
                assert_eq!(f.data.len(), Frame::byte_len(f.width, f.height, true));
                // P010: 10-bit values in the top bits, so the low 6 bits are zero.
                assert!(f.luma().as_chunks::<2>().0.iter().all(|b| b[0] & 0x3f == 0));
                got += 1;
            } else {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        }
        assert_eq!(got, 5);
    }

    /// Lists DirectShow devices and the NV12 modes of `DP_TEST_CAPTURE` when set.
    #[test]
    fn capture_device_modes() {
        let Some(name) = std::env::var("DP_TEST_CAPTURE").ok() else { return };
        let (video, audio) = list_devices().expect("devices");
        assert!(video.contains(&name), "{video:?}");
        assert!(audio.iter().any(|a| a.contains(&name)), "{audio:?}");
        let modes = list_modes(&name).expect("modes");
        for m in &modes {
            eprintln!("{}x{} {:.2}-{:.2} fps -> {:?}", m.width, m.height, m.min_fps, m.max_fps, m.rates());
        }
        assert!(modes.iter().any(|m| m.width == 3840 && m.height == 2160 && m.rates().contains(&60.0)));
    }
}
