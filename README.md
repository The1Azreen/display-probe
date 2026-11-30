# display-probe

A GPU video player and capture-card viewer with real-time upscaling and the
[fpsprobe](https://github.com/The1Azreen/fpsprobe) look, written in Rust.

![Live capture of a Nintendo Switch 2 through an Elgato 4K X at 3840×2160, 60 fps](docs/media/capture-switch2-4k60.jpg)
<sub>Live capture: Switch 2 through an Elgato 4K X at 3840×2160 60 fps, scaled to the
window on an RX 6800 XT. 59.7 fps shown, no frames skipped, 10 ms of audio buffered.</sub>

- **Any GPU:** rendering goes through wgpu (Vulkan or DirectX 12), so the same
  build runs on AMD, Intel and NVIDIA. The panel shows which GPU and backend are in use.
- **Upscaling:** each frame is converted from YUV and resampled straight to the
  window's pixel size on the GPU: Bilinear, Catmull-Rom or Lanczos-3 (anti-ringing),
  plus contrast-limited luma sharpening. The **Upscaler** switch (or U) turns it off
  for plain bilinear scaling, to compare.
- **Capture cards:** any DirectShow device (tested with an Elgato 4K X at 3840×2160
  60 fps NV12). Live mode always shows the newest frame and keeps audio within
  about 80 ms, so latency cannot build up. Like OBS or Elgato Studio, the live
  preview starts as soon as the app opens (the last device, or on a first run the
  first capture card found, in its best mode up to 60 fps). Previewing never records
  anything: recording is a separate button. The device menu in the top bar switches cards.
  `display-probe --capture "Elgato 4K X"` starts a device directly.
- **Recording:** **Record** (Ctrl+R) saves the capture card to MP4 or MKV with the
  GPU encoder (AMD AMF, NVIDIA NVENC or Intel Quick Sync; x264 as a fallback) and
  the card's audio. The preview's frames are handed straight to the encoder, so the
  device is never opened twice; 4K60 records with no lost frames on an RX 6800 XT.
- **Screenshots:** **Screenshot** (Ctrl+S) saves the current frame at full source
  resolution as PNG or JPEG, exactly as shown (HDR tone mapping and picture
  adjustments included).
- **Picture:** brightness, contrast, saturation, gamma and hue, and aspect modes:
  fit, stretch, fill (crop) or 1:1 pixels. They apply to the preview, projector and
  screenshots; recordings keep the original signal.
- **HDR screens:** on a display with Windows HDR on, Windows lifts near-black in
  normal (SDR) pictures, which makes dither and noise in dark scenes visible (a PS2
  through a scaler shows it clearly). display-probe detects HDR per display and shows
  dark levels as an SDR monitor would; it can be turned off under Picture.
- **Fullscreen:** F11 or a double-click shows only the video, like OBS's fullscreen
  preview; Esc returns to the window.
- **Settings:** recording and screenshot folders and formats, encoder, bitrate,
  audio output device, auto-start, and the hotkey list.
- **Projector:** like OBS's fullscreen projector. **Projector** in the top bar (or
  `--projector 2`) shows only the video, fullscreen on another monitor at that
  monitor's own resolution; Esc or a double-click closes it.
- **Audio:** played through the Windows default or a chosen output (WASAPI). For files the audio
  drives the clock, so picture and sound stay in sync.
- **HDR files:** 10-bit decoding (P010), PQ and HLG, BT.2020 to BT.709, and tone
  mapping to SDR: untouched below a knee, highlights rolled off so the source peak
  lands on white. SDR white and source peak are adjustable.
- **Decoding:** FFmpeg on PATH, with hardware decoding (D3D11VA/DXVA2) when available.

## Screenshots

| Upscaling a 960×540 video 2.4× (Lanczos-3) | HDR10 file tone-mapped to SDR |
|---|---|
| ![960×540 test pattern upscaled to 2300×1293 with Lanczos-3](docs/media/playback-upscale.jpg) | ![HDR10 test pattern with the HDR to SDR controls](docs/media/hdr10-tonemap.jpg) |

| Projector on Display 2 (fullscreen, 2560×1440) | Main window while projecting (4K60 capture) |
|---|---|
| ![Live 4K capture shown fullscreen on a 2560×1440 second monitor by the projector](docs/media/projector-display2.jpg) | ![Main window with Projector (on), live 4K60 capture at 59.8 fps](docs/media/projector-main.jpg) |

## Requirements

- Rust (stable, `x86_64-pc-windows-msvc`)
- FFmpeg and ffprobe on PATH

## Build and run

```powershell
cargo run --release -- path\to\video.mp4
```

Or start it without a file and use **Open video…** or the capture device menu, or
drop a file on the window. Space plays/pauses, Left/Right seeks 5 s, U toggles the
upscaler, Ctrl+S takes a screenshot, Ctrl+R starts or stops recording, and F11 or a
double-click toggles fullscreen (Esc leaves it). Set `WGPU_BACKEND=dx12` or `WGPU_BACKEND=vulkan` to choose the
graphics API.

## Tests

`cargo test` checks both shader variants, the uniform layout against the WGSL,
the aspect layouts and the CPU colour conversion used for screenshots. More tests run
only when pointed at real inputs:

```powershell
$env:DP_TEST_HDR = "path\to\hdr10.mkv"      # P010 decode of an HDR10 file
$env:DP_TEST_CAPTURE = "Elgato 4K X"         # device modes, and 6 s recorded with no lost frames
$env:DP_TEST_RECORD = "1"                    # encodes test frames, measures 4K throughput
cargo test --release
```

## Roadmap

- HDR capture (P010 over DirectShow needs a newer FFmpeg, or Media Foundation)
- HDR output to an HDR display instead of tone mapping to SDR
- AI upscaling through ONNX Runtime + DirectML (works on all three GPU vendors)

## License

MIT, see [LICENSE](LICENSE).

## Credits

Fjalla One by Sorkin Type, SIL Open Font License 1.1 (`assets/fonts/OFL.txt`).
