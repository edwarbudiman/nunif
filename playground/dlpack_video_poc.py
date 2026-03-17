"""
Proof of Concept: Zero-copy GPU video pipeline using PyAV's DLPack support

This PoC tests whether we can eliminate GPU<->CPU memory transfers in the
video processing pipeline by using:
  - CUVID hardware decoding (keeps frames on GPU)
  - DLPack for zero-copy VideoFrame <-> torch tensor conversion
  - NVENC hardware encoding (accepts GPU frames)

Requirements:
  - PyAV with DLPack support (PR #2155, requires PyAV > 15.0.0)
  - NVIDIA GPU with CUDA
  - FFmpeg built with CUVID and NVENC support

Related: https://github.com/nagadomi/nunif/issues/356

Usage:
  python playground/dlpack_video_poc.py --input video.mp4
  python playground/dlpack_video_poc.py --input video.mp4 --benchmark
"""
import argparse
import time
import sys

import torch
import numpy as np
import av


def check_capabilities():
    """Check what hardware acceleration is available."""
    caps = {}

    # PyAV version
    caps["pyav_version"] = av.__version__

    # DLPack support
    test_frame = av.VideoFrame(16, 16, "rgb24")
    caps["has_dlpack"] = hasattr(test_frame, "__dlpack__")
    caps["has_from_dlpack"] = hasattr(av.VideoFrame, "from_dlpack")

    # HWAccel
    try:
        from av.codec.hwaccel import HWAccel, hwdevices_available
        caps["hw_devices"] = hwdevices_available()
        caps["has_hwaccel"] = True
    except ImportError:
        caps["hw_devices"] = []
        caps["has_hwaccel"] = False

    # CUDA
    caps["has_cuda"] = torch.cuda.is_available()
    if caps["has_cuda"]:
        caps["cuda_device"] = torch.cuda.get_device_name(0)

    # NVENC
    caps["has_nvenc"] = (
        "h264_nvenc" in av.codec.codecs_available
        and "hevc_nvenc" in av.codec.codecs_available
    )

    # CUVID
    caps["has_cuvid"] = "h264_cuvid" in av.codec.codecs_available

    # HWAccel is_hw_owned parameter (added with dlpack PR)
    caps["has_hw_owned"] = False
    if caps["has_hwaccel"]:
        try:
            import inspect
            sig = inspect.signature(HWAccel)
            caps["has_hw_owned"] = "is_hw_owned" in sig.parameters
        except Exception:
            pass

    return caps


def print_capabilities(caps):
    print("=" * 60)
    print("Environment Capabilities")
    print("=" * 60)
    print(f"  PyAV version:        {caps['pyav_version']}")
    print(f"  DLPack export:       {caps['has_dlpack']}")
    print(f"  DLPack import:       {caps['has_from_dlpack']}")
    print(f"  HWAccel available:   {caps['has_hwaccel']}")
    print(f"  HW devices:          {caps['hw_devices']}")
    print(f"  CUDA available:      {caps['has_cuda']}")
    if caps["has_cuda"]:
        print(f"  CUDA device:         {caps['cuda_device']}")
    print(f"  NVENC available:     {caps['has_nvenc']}")
    print(f"  CUVID available:     {caps['has_cuvid']}")
    print(f"  is_hw_owned param:   {caps['has_hw_owned']}")
    print()

    # Determine what pipeline is possible
    if caps["has_dlpack"] and caps["has_cuvid"] and caps["has_nvenc"]:
        print("  >> Full zero-copy GPU pipeline is AVAILABLE")
    elif caps["has_dlpack"] and caps["has_cuda"]:
        print("  >> DLPack available but missing CUVID/NVENC for full pipeline")
    elif caps["has_cuda"]:
        print("  >> CUDA available but DLPack not supported in this PyAV version")
        print("  >> Will benchmark CPU-transfer path only")
    else:
        print("  >> No CUDA available, CPU-only mode")
    print("=" * 60)


# ---------------------------------------------------------------------------
# Path A: Current pipeline (CPU transfers)
# ---------------------------------------------------------------------------

def decode_to_tensor_cpu(frame, device):
    """Current approach: frame -> numpy (CPU) -> tensor (CPU) -> GPU."""
    use_16bit = frame.format.components[0].bits > 8
    fmt = "rgb48le" if use_16bit else "rgb24"
    arr = frame.to_ndarray(format=fmt)
    t = torch.from_numpy(arr)
    if device is not None and device != "cpu":
        t = t.to(device)
    # CHW float32
    return t.permute(2, 0, 1).contiguous().float() / torch.iinfo(t.dtype).max


def tensor_to_frame_cpu(tensor, use_16bit=False):
    """Current approach: GPU tensor -> CPU numpy -> VideoFrame."""
    if use_16bit:
        dtype = torch.uint16
        scale = 65535.0
    else:
        dtype = torch.uint8
        scale = 255.0
    arr = (tensor.permute(1, 2, 0).contiguous() * scale).round_().to(dtype).detach().cpu().numpy()
    fmt = "rgb48le" if arr.dtype == np.uint16 else "rgb24"
    return av.VideoFrame.from_ndarray(arr, format=fmt)


# ---------------------------------------------------------------------------
# Path B: DLPack pipeline (zero-copy GPU)
# ---------------------------------------------------------------------------

def decode_to_tensor_dlpack(frame, device):
    """DLPack approach: HW-decoded frame -> torch tensor (zero-copy on GPU).

    CUVID decodes to NV12 (Y plane + interleaved UV plane).
    We get the planes directly as GPU tensors via dlpack.
    """
    # frame.planes[0] = Y plane, frame.planes[1] = UV plane (interleaved)
    y = torch.from_dlpack(frame.planes[0])   # (H, W) uint8 on GPU
    uv = torch.from_dlpack(frame.planes[1])  # (H/2, W) uint8 on GPU

    # NV12 -> RGB conversion on GPU
    return nv12_to_rgb_gpu(y, uv)


def nv12_to_rgb_gpu(y_plane, uv_plane):
    """Convert NV12 (Y + interleaved UV) to RGB float tensor on GPU.

    This replaces PyAV's reformatter with a pure-torch GPU operation.
    Uses BT.709 full-range coefficients (appropriate for HD/4K content).

    NV12 full range: Y [0,255], U/V [0,255] with 128 as neutral.
    """
    h, w = y_plane.shape

    # Normalize to [0, 1] for Y, [-0.5, 0.5] for U/V
    y = y_plane.float() / 255.0   # (H, W)
    uv_f = uv_plane.float()       # (H/2, W)

    # Deinterleave UV
    u = uv_f[:, 0::2] / 255.0 - (128.0 / 255.0)  # (H/2, W/2)
    v = uv_f[:, 1::2] / 255.0 - (128.0 / 255.0)  # (H/2, W/2)

    # Upsample UV to match Y resolution (nearest neighbor for speed)
    u = u.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1)[:h, :w]
    v = v.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1)[:h, :w]

    # BT.709 full-range YCbCr -> RGB
    # R = Y + 1.5748 * Cr
    # G = Y - 0.1873 * Cb - 0.4681 * Cr
    # B = Y + 1.8556 * Cb
    r = y + 1.5748 * v
    g = y - 0.1873 * u - 0.4681 * v
    b = y + 1.8556 * u

    rgb = torch.stack([r, g, b], dim=0).clamp(0.0, 1.0)  # CHW float32
    return rgb


def rgb_to_nv12_gpu(rgb_tensor):
    """Convert RGB float CHW tensor to NV12 planes on GPU.

    Uses BT.709 full-range coefficients (inverse of nv12_to_rgb_gpu).
    Returns (y_plane, uv_plane) as uint8 GPU tensors suitable for
    VideoFrame.from_dlpack().
    """
    r, g, b = rgb_tensor[0], rgb_tensor[1], rgb_tensor[2]

    # BT.709 full-range RGB -> YCbCr
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    cb = -0.1146 * r - 0.3854 * g + 0.5000 * b
    cr = 0.5000 * r - 0.4542 * g - 0.0458 * b

    # Scale to [0, 255] uint8
    y_plane = (y.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)  # (H, W)

    # Subsample chroma (average 2x2 blocks)
    h, w = y_plane.shape
    cb_full = (cb + 128.0 / 255.0).clamp(0.0, 1.0)
    cr_full = (cr + 128.0 / 255.0).clamp(0.0, 1.0)

    cb_sub = cb_full[:h // 2 * 2, :w // 2 * 2].reshape(h // 2, 2, w // 2, 2).mean(dim=(1, 3))
    cr_sub = cr_full[:h // 2 * 2, :w // 2 * 2].reshape(h // 2, 2, w // 2, 2).mean(dim=(1, 3))

    cb_sub = (cb_sub * 255.0).round().to(torch.uint8)
    cr_sub = (cr_sub * 255.0).round().to(torch.uint8)

    # Interleave U and V into NV12 UV plane
    uv_plane = torch.stack([cb_sub, cr_sub], dim=-1).reshape(h // 2, w // 2 * 2)

    return y_plane, uv_plane


def tensor_to_frame_dlpack(tensor, use_16bit=False):
    """DLPack approach: GPU tensor -> VideoFrame (zero-copy on GPU)."""
    y_plane, uv_plane = rgb_to_nv12_gpu(tensor)
    return av.VideoFrame.from_dlpack((y_plane, uv_plane))


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

def dummy_process(tensor):
    """Simulate a lightweight GPU operation (e.g., brightness adjust)."""
    return (tensor * 1.05).clamp(0.0, 1.0)


def benchmark_cpu_path(input_path, device, num_frames=100):
    """Benchmark the current CPU-transfer pipeline."""
    container = av.open(input_path, **{"mode": "r", "metadata_errors": "ignore"})
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"

    times = {"decode": 0, "to_tensor": 0, "process": 0, "to_frame": 0}
    count = 0

    for packet in container.demux([stream]):
        for frame in packet.decode():
            if count >= num_frames:
                break

            t0 = time.perf_counter()
            # to_tensor includes decode-to-numpy + numpy-to-torch + CPU-to-GPU
            t1 = time.perf_counter()
            tensor = decode_to_tensor_cpu(frame, device)
            if device != "cpu":
                torch.cuda.synchronize()
            t2 = time.perf_counter()
            result = dummy_process(tensor)
            if device != "cpu":
                torch.cuda.synchronize()
            t3 = time.perf_counter()
            out_frame = tensor_to_frame_cpu(result)
            t4 = time.perf_counter()

            times["decode"] += t1 - t0
            times["to_tensor"] += t2 - t1
            times["process"] += t3 - t2
            times["to_frame"] += t4 - t3
            count += 1

        if count >= num_frames:
            break

    container.close()
    return times, count


def benchmark_dlpack_path(input_path, device, num_frames=100):
    """Benchmark the zero-copy DLPack pipeline (requires CUVID + DLPack)."""
    from av.codec.hwaccel import HWAccel

    hwaccel = HWAccel(
        device_type="cuda",
        device=0,
        allow_software_fallback=False,
        is_hw_owned=True,
    )

    container = av.open(input_path, hwaccel=hwaccel, mode="r", metadata_errors="ignore")
    stream = container.streams.video[0]

    times = {"decode": 0, "to_tensor": 0, "process": 0, "to_frame": 0}
    count = 0

    for packet in container.demux([stream]):
        for frame in packet.decode():
            if count >= num_frames:
                break

            t0 = time.perf_counter()
            t1 = time.perf_counter()
            tensor = decode_to_tensor_dlpack(frame, device)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            result = dummy_process(tensor)
            torch.cuda.synchronize()
            t3 = time.perf_counter()
            out_frame = tensor_to_frame_dlpack(result)
            t4 = time.perf_counter()

            times["decode"] += t1 - t0
            times["to_tensor"] += t2 - t1
            times["process"] += t3 - t2
            times["to_frame"] += t4 - t3
            count += 1

        if count >= num_frames:
            break

    container.close()
    return times, count


def print_benchmark(label, times, count):
    print(f"\n--- {label} ({count} frames) ---")
    total = sum(times.values())
    for name, t in times.items():
        per_frame_ms = (t / count * 1000) if count > 0 else 0
        pct = (t / total * 100) if total > 0 else 0
        print(f"  {name:>12s}: {per_frame_ms:7.2f} ms/frame  ({pct:5.1f}%)")
    fps = count / total if total > 0 else 0
    print(f"  {'TOTAL':>12s}: {total / count * 1000:7.2f} ms/frame  ({fps:.1f} fps)")


# ---------------------------------------------------------------------------
# Simple decode test (works without CUDA)
# ---------------------------------------------------------------------------

def test_cpu_roundtrip(input_path, device="cpu"):
    """Test that CPU path roundtrip works correctly."""
    print(f"\nTesting CPU roundtrip (device={device})...")
    container = av.open(input_path, mode="r", metadata_errors="ignore")
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"

    for packet in container.demux([stream]):
        for frame in packet.decode():
            print(f"  Input frame: {frame.width}x{frame.height} {frame.format.name}")

            tensor = decode_to_tensor_cpu(frame, device)
            print(f"  Tensor: shape={list(tensor.shape)} dtype={tensor.dtype} device={tensor.device}")
            print(f"  Value range: [{tensor.min().item():.3f}, {tensor.max().item():.3f}]")

            out_frame = tensor_to_frame_cpu(tensor)
            print(f"  Output frame: {out_frame.width}x{out_frame.height} {out_frame.format.name}")
            print("  CPU roundtrip: OK")
            container.close()
            return True

    container.close()
    return False


def test_dlpack_roundtrip(input_path):
    """Test DLPack zero-copy roundtrip (requires CUVID + DLPack PyAV)."""
    print("\nTesting DLPack roundtrip...")
    from av.codec.hwaccel import HWAccel

    hwaccel = HWAccel(
        device_type="cuda",
        device=0,
        allow_software_fallback=False,
        is_hw_owned=True,
    )

    container = av.open(input_path, hwaccel=hwaccel, mode="r", metadata_errors="ignore")
    stream = container.streams.video[0]

    for packet in container.demux([stream]):
        for frame in packet.decode():
            print(f"  HW decoded frame: {frame.width}x{frame.height} format={frame.format.name}")

            # Test dlpack export
            y = torch.from_dlpack(frame.planes[0])
            uv = torch.from_dlpack(frame.planes[1])
            print(f"  Y plane:  shape={list(y.shape)} device={y.device}")
            print(f"  UV plane: shape={list(uv.shape)} device={uv.device}")

            # Convert to RGB on GPU
            rgb = nv12_to_rgb_gpu(y, uv)
            print(f"  RGB tensor: shape={list(rgb.shape)} device={rgb.device}")

            # Process
            result = dummy_process(rgb)

            # Convert back to NV12
            y_out, uv_out = rgb_to_nv12_gpu(result)
            print(f"  Y out:  shape={list(y_out.shape)} device={y_out.device}")
            print(f"  UV out: shape={list(uv_out.shape)} device={uv_out.device}")

            # Create frame via dlpack
            out_frame = av.VideoFrame.from_dlpack((y_out, uv_out))
            print(f"  Output frame: {out_frame.width}x{out_frame.height}")
            print("  DLPack roundtrip: OK")
            container.close()
            return True

    container.close()
    return False


# ---------------------------------------------------------------------------
# GPU-side YUV<->RGB accuracy test (works without DLPack)
# ---------------------------------------------------------------------------

def test_yuv_rgb_accuracy(device="cpu"):
    """Test YUV<->RGB conversion accuracy using synthetic data."""
    print(f"\nTesting NV12 <-> RGB conversion accuracy (device={device})...")

    h, w = 64, 64

    # Test 1: Smooth gradient (realistic - chroma subsampling is benign)
    print("  [Smooth gradient]")
    gy = torch.linspace(0, 1, h, device=device).unsqueeze(1).expand(h, w)
    gx = torch.linspace(0, 1, w, device=device).unsqueeze(0).expand(h, w)
    rgb_smooth = torch.stack([gy, gx, 1.0 - gy], dim=0)  # CHW

    y, uv = rgb_to_nv12_gpu(rgb_smooth)
    rgb_back = nv12_to_rgb_gpu(y, uv)
    diff = (rgb_smooth - rgb_back).abs()
    print(f"    Max error:  {diff.max().item():.4f}")
    print(f"    Mean error: {diff.mean().item():.4f}")

    # Test 2: Solid color patches (no subsampling loss)
    print("  [Solid color patches]")
    for name, color in [("red", [1, 0, 0]), ("green", [0, 1, 0]), ("blue", [0, 0, 1]),
                         ("white", [1, 1, 1]), ("gray50", [0.5, 0.5, 0.5])]:
        rgb_solid = torch.tensor(color, device=device, dtype=torch.float32).view(3, 1, 1).expand(3, h, w)
        y, uv = rgb_to_nv12_gpu(rgb_solid)
        rgb_back = nv12_to_rgb_gpu(y, uv)
        err = (rgb_solid - rgb_back).abs().max().item()
        status = "OK" if err < 0.02 else "WARN"
        print(f"    {name:>8s}: max_err={err:.4f}  [{status}]")

    # Test 3: Random data (worst case - high-frequency chroma)
    print("  [Random pixels (worst case for 4:2:0 subsampling)]")
    rgb_rand = torch.rand(3, h, w, device=device)
    y, uv = rgb_to_nv12_gpu(rgb_rand)
    rgb_back = nv12_to_rgb_gpu(y, uv)
    diff = (rgb_rand - rgb_back).abs()
    print(f"    Max error:  {diff.max().item():.4f} (high error expected due to chroma subsampling)")
    print(f"    Mean error: {diff.mean().item():.4f}")
    print("  Note: Real video has smooth chroma, so actual error will be close to the gradient test.")


def main():
    parser = argparse.ArgumentParser(description="DLPack video pipeline PoC")
    parser.add_argument("--input", type=str, help="Input video file for testing")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark comparison")
    parser.add_argument("--num-frames", type=int, default=100, help="Number of frames to benchmark")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda:0 or cpu)")
    args = parser.parse_args()

    # Check capabilities
    caps = check_capabilities()
    print_capabilities(caps)

    # Pick device
    if args.device:
        device = args.device
    elif caps["has_cuda"]:
        device = "cuda:0"
    else:
        device = "cpu"

    # Always test YUV<->RGB accuracy (no video file needed)
    test_yuv_rgb_accuracy(device)

    if not args.input:
        print("\nNo input video specified. Use --input to test with a video file.")
        print("Example: python playground/dlpack_video_poc.py --input video.mp4 --benchmark")
        return

    # Test CPU roundtrip (always works)
    test_cpu_roundtrip(args.input, device)

    # Test DLPack roundtrip if available
    if caps["has_dlpack"] and caps["has_cuvid"]:
        try:
            test_dlpack_roundtrip(args.input)
        except Exception as e:
            print(f"\n  DLPack roundtrip FAILED: {e}")
    else:
        missing = []
        if not caps["has_dlpack"]:
            missing.append("DLPack support in PyAV")
        if not caps["has_cuvid"]:
            missing.append("CUVID decoder")
        print(f"\n  Skipping DLPack test (missing: {', '.join(missing)})")

    # Benchmark
    if args.benchmark:
        print("\n" + "=" * 60)
        print("Benchmark")
        print("=" * 60)

        times_cpu, count_cpu = benchmark_cpu_path(args.input, device, args.num_frames)
        print_benchmark(f"CPU Path (device={device})", times_cpu, count_cpu)

        if caps["has_dlpack"] and caps["has_cuvid"]:
            try:
                times_dlpack, count_dlpack = benchmark_dlpack_path(args.input, device, args.num_frames)
                print_benchmark("DLPack Path (zero-copy GPU)", times_dlpack, count_dlpack)

                # Comparison
                total_cpu = sum(times_cpu.values()) / count_cpu
                total_dlpack = sum(times_dlpack.values()) / count_dlpack
                speedup = total_cpu / total_dlpack if total_dlpack > 0 else 0
                print(f"\n  Speedup: {speedup:.2f}x")
            except Exception as e:
                print(f"\n  DLPack benchmark FAILED: {e}")
        else:
            print("\n  DLPack benchmark skipped (not available)")


if __name__ == "__main__":
    main()
