//! Audio playback: a second FFmpeg process decodes (or captures) to f32 PCM at
//! the output device's own rate and channel count, and cpal (WASAPI) plays it.
//!
//! The samples the device has actually consumed drive the media clock for
//! files, so picture follows sound. Live sources keep the queue short instead.

use crate::video::{Input, Source, command};
use anyhow::{Context, Result, anyhow};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::collections::VecDeque;
use std::io::Read;
use std::process::{Child, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

/// State shared with the device callback and the feeder thread.
pub struct Shared {
    queue: Mutex<VecDeque<f32>>,
    /// Frames (samples per channel) the device has played since start.
    played: AtomicU64,
    paused: AtomicBool,
    /// The feeder reached the end of the stream.
    finished: AtomicBool,
    stop: AtomicBool,
    volume: AtomicU32,
    pub rate: u32,
    pub channels: u16,
    live: bool,
}

impl Shared {
    pub fn played_secs(&self) -> f64 {
        self.played.load(Ordering::Relaxed) as f64 / self.rate as f64
    }
    pub fn set_paused(&self, paused: bool) {
        self.paused.store(paused, Ordering::Relaxed);
    }
    pub fn set_volume(&self, v: f32) {
        self.volume.store(v.to_bits(), Ordering::Relaxed);
    }
    /// Decoding has ended and everything decoded has been played.
    pub fn drained(&self) -> bool {
        self.finished.load(Ordering::Relaxed) && self.queue.lock().unwrap().is_empty()
    }
    /// Queued audio in milliseconds (live latency indicator).
    pub fn queued_ms(&self) -> f64 {
        let n = self.queue.lock().unwrap().len();
        n as f64 / (self.rate as f64 * self.channels as f64) * 1000.0
    }
}

pub struct Audio {
    stream: cpal::Stream,
    pub shared: Arc<Shared>,
    child: Child,
    feeder: Option<JoinHandle<()>>,
    pub device_name: String,
}

fn device_name(d: &cpal::Device) -> Option<String> {
    d.description().ok().map(|d| d.name().to_string())
}

/// Names of the audio outputs (speakers, headphones…).
pub fn output_devices() -> Vec<String> {
    cpal::default_host().output_devices().map(|ds| ds.filter_map(|d| device_name(&d)).collect()).unwrap_or_default()
}

impl Audio {
    /// Starts audio for `src` at `start` seconds on the output named `output`
    /// (the Windows default when `None` or not found); `Ok(None)` when it has no audio.
    pub fn start(src: &Source, start: f64, volume: f32, paused: bool, output: Option<&str>) -> Result<Option<Self>> {
        let has_audio = match &src.input {
            Input::File(_) => src.info.has_audio,
            Input::Capture(c) => c.audio.is_some(),
        };
        if !has_audio {
            return Ok(None);
        }
        let host = cpal::default_host();
        let chosen =
            output.and_then(|want| host.output_devices().ok()?.find(|d| device_name(d).as_deref() == Some(want)));
        let device = match chosen {
            Some(d) => d,
            None => host.default_output_device().context("no audio output device")?,
        };
        let device_name = device_name(&device).unwrap_or_else(|| "Default output".into());
        let supported = device.default_output_config().map_err(|e| anyhow!("audio output: {e}"))?;
        if supported.sample_format() != cpal::SampleFormat::F32 {
            return Err(anyhow!("audio output uses {:?} samples; only f32 is supported", supported.sample_format()));
        }
        let config: cpal::StreamConfig = supported.config();
        let live = matches!(src.input, Input::Capture(_));
        let shared = Arc::new(Shared {
            queue: Mutex::new(VecDeque::new()),
            played: AtomicU64::new(0),
            paused: AtomicBool::new(paused),
            finished: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            volume: AtomicU32::new(volume.to_bits()),
            rate: config.sample_rate,
            channels: config.channels,
            live,
        });

        // FFmpeg resamples to exactly what the device plays.
        let mut cmd = command("ffmpeg");
        cmd.args(["-v", "error", "-nostdin"]);
        match &src.input {
            Input::File(path) => {
                if start > 0.0 {
                    cmd.args(["-ss", &format!("{start:.3}")]);
                }
                cmd.arg("-i").arg(path).args(["-map", "0:a:0", "-vn", "-sn"]);
            }
            Input::Capture(c) => {
                cmd.args(["-f", "dshow", "-audio_buffer_size", "20"])
                    .arg("-i")
                    .arg(format!("audio={}", c.audio.as_deref().unwrap_or_default()));
            }
        }
        cmd.args(["-ac", &config.channels.to_string(), "-ar", &config.sample_rate.to_string(), "-f", "f32le", "-"])
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let mut child = cmd.spawn().context("failed to run ffmpeg for audio")?;
        let mut stdout = child.stdout.take().context("ffmpeg has no stdout")?;

        let feed = shared.clone();
        let feeder = std::thread::spawn(move || {
            // About one second ahead for files; live audio is never held back.
            let ahead = feed.rate as usize * feed.channels as usize;
            let mut buf = vec![0u8; 16 * 1024];
            loop {
                if feed.stop.load(Ordering::Relaxed) {
                    break;
                }
                if !feed.live && feed.queue.lock().unwrap().len() > ahead {
                    std::thread::sleep(Duration::from_millis(5));
                    continue;
                }
                match stdout.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        let whole = n - n % 4;
                        let mut q = feed.queue.lock().unwrap();
                        q.extend(buf[..whole].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)));
                        // Read granularity is bytes; keep a partial sample for the next read.
                        if whole < n {
                            let rest = n - whole;
                            buf.copy_within(whole..n, 0);
                            drop(q);
                            if stdout.read_exact(&mut buf[rest..4]).is_ok() {
                                feed.queue
                                    .lock()
                                    .unwrap()
                                    .push_back(f32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]));
                            }
                        }
                    }
                }
            }
            feed.finished.store(true, Ordering::Relaxed);
        });

        let cb = shared.clone();
        let channels = config.channels as usize;
        // Live: at most ~80 ms queued; anything older is dropped to keep latency low.
        let live_max = (shared.rate as usize * channels * 80 / 1000).max(channels * 256);
        let stream = device
            .build_output_stream::<f32, _, _>(
                config,
                move |data: &mut [f32], _| {
                    if cb.paused.load(Ordering::Relaxed) {
                        data.fill(0.0);
                        return;
                    }
                    let vol = f32::from_bits(cb.volume.load(Ordering::Relaxed));
                    let mut q = cb.queue.lock().unwrap();
                    if cb.live && q.len() > live_max {
                        let excess = q.len() - live_max / 2;
                        q.drain(..excess - excess % channels);
                    }
                    let n = q.len().min(data.len());
                    let n = n - n % channels;
                    for (out, s) in data[..n].iter_mut().zip(q.drain(..n)) {
                        *out = s * vol;
                    }
                    data[n..].fill(0.0);
                    cb.played.fetch_add((n / channels) as u64, Ordering::Relaxed);
                },
                |e| eprintln!("audio stream error: {e}"),
                None,
            )
            .map_err(|e| anyhow!("audio output: {e}"))?;
        stream.play().map_err(|e| anyhow!("audio output: {e}"))?;
        Ok(Some(Self { stream, shared, child, feeder: Some(feeder), device_name }))
    }
}

impl Drop for Audio {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        let _ = self.stream.pause();
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(f) = self.feeder.take() {
            let _ = f.join();
        }
    }
}
