# display-probe

A GPU video player and capture-card viewer with real-time upscaling and the
[fpsprobe](https://github.com/The1Azreen/fpsprobe) look, written in Rust.

- **Any GPU:** rendering goes through wgpu (Vulkan or DirectX 12), so the same
  build runs on AMD, Intel and NVIDIA. The panel shows which GPU and backend are in use.
- **Upscaling:** each frame is converted from YUV and resampled straight to the
  window's pixel size on the GPU: Bilinear, Catmull-Rom or Lanczos-3 (anti-ringing),
  plus contrast-limited luma sharpening.
- **Capture cards:** any DirectShow device (tested with an Elgato 4K X at 3840×2160
  60 fps NV12). Live mode always shows the newest frame and keeps audio within
  about 80 ms, so latency cannot build up.
- **Audio:** played through the default Windows output (WASAPI). For files the audio
  drives the clock, so picture and sound stay in sync.
- **HDR files:** 10-bit decoding (P010), PQ and HLG, BT.2020 to BT.709, and tone
  mapping to SDR with adjustable SDR white and source peak.
- **Decoding:** FFmpeg on PATH, with hardware decoding (D3D11VA/DXVA2) when available.

## Requirements

- Rust (stable, `x86_64-pc-windows-msvc`)
- FFmpeg and ffprobe on PATH

## Build and run

```powershell
cargo run --release -- path\to\video.mp4
```

Or start it without a file and use **Open video…** / **Capture card…**, or drop a
file on the window. Space plays/pauses, Left/Right seeks 5 s and a double-click
toggles fullscreen. Set `WGPU_BACKEND=dx12` or `WGPU_BACKEND=vulkan` to choose the
graphics API.

## Tests

`cargo test` checks both shader variants and the uniform layout. Two more tests run
only when pointed at real inputs:

```powershell
$env:DP_TEST_HDR = "path\to\hdr10.mkv"      # P010 decode of an HDR10 file
$env:DP_TEST_CAPTURE = "Elgato 4K X"         # device and mode listing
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
