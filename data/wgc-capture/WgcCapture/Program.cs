using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.WindowsRuntime;
using SharpDX.Direct3D11;
using Windows.Graphics.Capture;
using Windows.Graphics.DirectX;
using Windows.Graphics.DirectX.Direct3D11;
using Windows.Graphics.Imaging;
using Device = SharpDX.Direct3D11.Device;

if (args.Length < 2) { Console.Error.WriteLine("Usage: wgc-capture <windowTitle> <framerate>"); return 1; }
var title = args[0]; var fps = int.Parse(args[1]);
var hwnd = Native.FindWindowByPartialTitle(title);
if (hwnd == IntPtr.Zero) {
    Console.Error.WriteLine($"Window '{title}' not found. Visible windows:");
    Native.EnumWindows((h, _) => {
        var sb = new System.Text.StringBuilder(256);
        Native.GetWindowText(h, sb, 256);
        if (sb.Length > 0 && Native.IsWindowVisible(h))
            Console.Error.WriteLine($"  [{h}] {sb}");
        return true;
    }, IntPtr.Zero);
    return 1;
}

try
{
    var item = CaptureHelper.CreateItemForWindow(hwnd);
    var size = item.Size;
    Console.Error.WriteLine($"SIZE:{size.Width}x{size.Height}");

    var winrtDevice = WinRTDevice.Create();

    using var pool = Direct3D11CaptureFramePool.CreateFreeThreaded(
        winrtDevice, DirectXPixelFormat.B8G8R8A8UIntNormalized, 2, size);
    using var session = pool.CreateCaptureSession(item);

    var done = new TaskCompletionSource();
    var stdout = Console.OpenStandardOutput();
    bool sizeSent = false;

    pool.FrameArrived += (s, _) =>
    {
        try
        {
            using var frame = pool.TryGetNextFrame();
            if (frame == null) return;
            var task = SoftwareBitmap.CreateCopyFromSurfaceAsync(frame.Surface);
            task.AsTask().Wait(5000);
            if (task.Status != Windows.Foundation.AsyncStatus.Completed) return;
            using var bitmap = task.GetResults();
            if (!sizeSent) { Console.Error.WriteLine($"FRAMES:{bitmap.PixelWidth}x{bitmap.PixelHeight}"); sizeSent = true; }
            using var bgra = SoftwareBitmap.Convert(bitmap, BitmapPixelFormat.Bgra8, BitmapAlphaMode.Premultiplied);
            int frameSize = bgra.PixelWidth * bgra.PixelHeight * 4;
            byte[] frameData = new byte[frameSize];
            bgra.CopyToBuffer(frameData.AsBuffer());
            stdout.Write(frameData, 0, frameSize);
            stdout.Flush();
        }
        catch (Exception ex) { Console.Error.WriteLine($"FRAME_ERR: {ex.Message}"); }
    };

    session.IsCursorCaptureEnabled = false;
    session.StartCapture();
    Console.Error.WriteLine("READY");
    Console.CancelKeyPress += (_, e) => { e.Cancel = true; done.TrySetResult(); };
    await done.Task;
    return 0;
}
catch (Exception ex) { Console.Error.WriteLine($"ERROR: {ex}"); return 1; }

// === WinRT Device Creation via Windows API ===
static class WinRTDevice
{
    public static IDirect3DDevice Create()
    {
        // Create D3D11 device
        int hr = NativeD3D.D3D11CreateDevice(IntPtr.Zero, 1 /*HARDWARE*/, IntPtr.Zero,
            0x20 /*BGRA_SUPPORT*/, null, 0, 7 /*SDK_VERSION*/,
            out IntPtr d3dDevice, out _, out IntPtr ctx);
        if (hr != 0) throw new Exception($"D3D11CreateDevice failed: 0x{hr:X8}");
        try {
            // Get DXGI device
            Guid dxgiIid = new Guid("54ec77fa-1377-44e6-8c32-88fd5f44c84c");
            hr = Marshal.QueryInterface(d3dDevice, ref dxgiIid, out IntPtr dxgiDevice);
            if (hr != 0) throw new Exception($"QI IDXGIDevice failed: 0x{hr:X8}");
            try {
                // Call the official Windows API
                hr = NativeD3D.CreateDirect3D11DeviceFromDXGIDevice(dxgiDevice, out IntPtr inspectable);
                if (hr != 0) throw new Exception($"CreateDirect3D11DeviceFromDXGIDevice failed: 0x{hr:X8}");
                try {
                    return WinRTHelper.Wrap<IDirect3DDevice>(inspectable);
                }
                finally { Marshal.Release(inspectable); }
            }
            finally { Marshal.Release(dxgiDevice); }
        }
        finally {
            Marshal.Release(d3dDevice);
            if (ctx != IntPtr.Zero) Marshal.Release(ctx);
        }
    }
}

// === CsWinRT Wrapper (reflection-based) ===
static class WinRTHelper
{
    public static T Wrap<T>(IntPtr ptr) where T : class
    {
        var winrtAsm = AppDomain.CurrentDomain.GetAssemblies()
            .FirstOrDefault(a => a.GetName().Name == "WinRT.Runtime")
            ?? throw new Exception("WinRT.Runtime not found");
        var openType = winrtAsm.GetType("WinRT.MarshalInspectable`1")
            ?? throw new Exception("MarshalInspectable`1 not found");
        var closedType = openType.MakeGenericType(typeof(T));
        var fromAbi = closedType.GetMethod("FromAbi", BindingFlags.Public | BindingFlags.Static)
            ?? throw new Exception("FromAbi not found");
        return (T)fromAbi.Invoke(null, new object[] { ptr })!;
    }
}

// === GraphicsCaptureItem Factory ===
static class CaptureHelper
{
    [DllImport("api-ms-win-core-winrt-l1-1-0.dll")]
    private static extern int RoGetActivationFactory(IntPtr classId, ref Guid iid, out IntPtr factory);

    [DllImport("api-ms-win-core-winrt-string-l1-1-0.dll")]
    private static extern int WindowsCreateString([MarshalAs(UnmanagedType.LPWStr)] string s, uint len, out IntPtr hstr);

    [DllImport("api-ms-win-core-winrt-string-l1-1-0.dll")]
    private static extern int WindowsDeleteString(IntPtr hstr);

    public static GraphicsCaptureItem CreateItemForWindow(IntPtr hwnd)
    {
        IntPtr hstr = IntPtr.Zero;
        int hr = WindowsCreateString("Windows.Graphics.Capture.GraphicsCaptureItem",
            (uint)"Windows.Graphics.Capture.GraphicsCaptureItem".Length, out hstr);
        if (hr != 0) throw new Exception($"WindowsCreateString failed: 0x{hr:X8}");
        try {
            Guid interopIid = new Guid("3628E81B-3CAC-4C60-B7F4-23CE0E0C3356");
            hr = RoGetActivationFactory(hstr, ref interopIid, out IntPtr pInterop);
            if (hr != 0) throw new Exception($"RoGetActivationFactory failed: 0x{hr:X8}");
            try {
                var interop = (IWinRTCaptureInterop)Marshal.GetObjectForIUnknown(pInterop);
                Guid captureIid = new Guid("79c3f95b-31f7-4ec2-a464-632ef5d30760");
                hr = interop.CreateForWindow(hwnd, captureIid, out IntPtr ptr);
                if (hr != 0) throw new Exception($"CreateForWindow failed: 0x{hr:X8}");
                try { return WinRTHelper.Wrap<GraphicsCaptureItem>(ptr); }
                finally { Marshal.Release(ptr); }
            }
            finally { Marshal.Release(pInterop); }
        }
        finally { WindowsDeleteString(hstr); }
    }
}

// === Native Interop ===
static class NativeD3D
{
    [DllImport("d3d11.dll")]
    public static extern int D3D11CreateDevice(IntPtr adapter, int driverType, IntPtr sw, uint flags,
        int[]? featureLevels, uint numLevels, uint sdkVersion,
        out IntPtr device, out int fl, out IntPtr ctx);

    [DllImport("d3d11.dll")]
    public static extern int CreateDirect3D11DeviceFromDXGIDevice(IntPtr dxgiDevice, out IntPtr inspectable);
}

// === COM Interfaces ===
[ComImport, Guid("3628E81B-3CAC-4C60-B7F4-23CE0E0C3356")]
[InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IWinRTCaptureInterop
{
    [PreserveSig] int CreateForWindow(IntPtr hwnd, [MarshalAs(UnmanagedType.LPStruct)] Guid iid, out IntPtr result);
    [PreserveSig] int CreateForMonitor(IntPtr monitor, [MarshalAs(UnmanagedType.LPStruct)] Guid iid, out IntPtr result);
}

[ComImport, Guid("5B0D3235-4DBA-4D44-865E-8F1D0E4FD04D")]
[InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMemoryBufferByteAccess
{
    void GetBuffer(out byte[] data, out uint capacity);
}

// === Window Helpers ===
static class Native
{
    [DllImport("user32.dll")] public static extern IntPtr FindWindow(string? c, string w);
    [DllImport("user32.dll")] public static extern bool EnumWindows(EnumWindowsProc lpEnumFunc, IntPtr lParam);
    [DllImport("user32.dll")] public static extern int GetWindowText(IntPtr hWnd, System.Text.StringBuilder s, int max);
    [DllImport("user32.dll")] public static extern int GetWindowTextLength(IntPtr hWnd);
    [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr hWnd);
    public delegate bool EnumWindowsProc(IntPtr hWnd, IntPtr lParam);

    [DllImport("user32.dll")] static extern bool GetWindowRect(IntPtr hWnd, out RECT lpRect);
    struct RECT { public int Left, Top, Right, Bottom; }

    public static IntPtr FindWindowByPartialTitle(string partialTitle)
    {
        IntPtr found = IntPtr.Zero;
        string lower = partialTitle.ToLower();
        EnumWindows((hWnd, _) => {
            int len = GetWindowTextLength(hWnd);
            if (len == 0) return true;
            var sb = new System.Text.StringBuilder(len + 1);
            GetWindowText(hWnd, sb, len + 1);
            if (!sb.ToString().ToLower().Contains(lower) || !IsWindowVisible(hWnd)) return true;
            // Skip tiny windows (HLAE loader, popups, etc.)
            GetWindowRect(hWnd, out RECT r);
            if (r.Right - r.Left < 400 || r.Bottom - r.Top < 300) return true;
            found = hWnd; return false;
        }, IntPtr.Zero);
        return found;
    }
}
