# WgcCapture — Windows.Graphics.Capture CLI Tool

Captures window content from the GPU compositor (DWM) using
[Windows.Graphics.Capture](https://learn.microsoft.com/en-us/windows/uwp/audio-video-camera/screen-capture)
API. Outputs raw BGRA frames to stdout for piping to ffmpeg or other encoders.

Unlike `ffmpeg gdigrab`, WGC captures the actual window pixels from the compositor,
so the target window can be occluded, minimized, or on a different virtual desktop.

## Usage

```
WgcCapture.exe <windowTitle> <framerate>
```

- `windowTitle` — partial, case-insensitive match against visible window titles
- `framerate` — integer FPS for the capture frame pool

### Output

| Stream | Content |
|--------|---------|
| **stderr** | Status messages: `SIZE:WxH`, `READY`, `FRAMES:WxH`, `FRAME_ERR:...`, `ERROR:...` |
| **stdout** | Raw BGRA (B8G8R8A8 premultiplied) frames, `W * H * 4` bytes each, back-to-back |

### Stop

- Send Ctrl+C (SIGINT) to the process
- Or kill the process — ffmpeg will receive EOF on its stdin and finish normally

## Pipeline Example

```bash
# Capture Edge browser at 30 fps, encode to MP4
WgcCapture.exe "Edge" 30 | ffmpeg -f rawvideo -pix_fmt bgra -s 1920x1032 -r 30 -i pipe:0 \
  -c:v libx264 -preset ultrafast -crf 18 -pix_fmt yuv420p output.mp4
```

The `-s WxH` dimensions must match the `SIZE:` line from WgcCapture's stderr output.

## Building

```bash
dotnet publish -c Release -o ../deps/wgc
```

Requires:
- .NET 10 SDK
- Windows 10 version 1903 (May 2019 Update) or newer
- SharpDX.Direct3D11 NuGet package (auto-restored)

## Architecture

```
user32!EnumWindows → HWND
  → IGraphicsCaptureItemInterop::CreateForWindow
    → GraphicsCaptureItem (WinRT)

D3D11CreateDevice → IDXGIDevice
  → CreateDirect3D11DeviceFromDXGIDevice (d3d11.dll P/Invoke)
    → IDirect3DDevice (WinRT, via CsWinRT MarshalInspectable)

Direct3D11CaptureFramePool.CreateFreeThreaded(device, ...)
  → FrameArrived event
    → SoftwareBitmap.CreateCopyFromSurfaceAsync
      → SoftwareBitmap.Convert → BGRA8
        → CopyToBuffer → stdout.Write → stdout.Flush
```

### COM Interop Notes

- `IDirect3DDxgiInterfaceAccess` GUID: `{A9B3D012-3DF2-4EE3-B8D1-8695F457D3C1}`
- `IGraphicsCaptureItem` (default interface) GUID: `{79C3F95B-31F7-4EC2-A464-632EF5D30760}`
- WinRT types are wrapped via CsWinRT's `MarshalInspectable<T>.FromAbi` (reflection-based)
- `IMemoryBufferByteAccess` direct COM cast fails due to CsWinRT RCW; use `SoftwareBitmap.CopyToBuffer` instead

### Known Issue

Do NOT use `Task.Run(() => { Console.OpenStandardInput().ReadByte(); })` on a background thread —
it prevents the WinRT `FrameArrived` event from firing. Use Ctrl+C or process kill for shutdown.

## License

MIT
