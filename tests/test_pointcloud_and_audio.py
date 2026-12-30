"""Tests for 3D point cloud geometry, RGB-D registration, PLY export, rendering & acoustic DOA."""

from __future__ import annotations

import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from orbbec_pro.audio_array import (
    capture_audio_chunk,
    discover_astra_audio_device,
    estimate_sound_doa,
    set_mic_gain_db,
)
from orbbec_pro.pointcloud import (
    align_ir_to_depth_grid,
    align_rgb_to_depth,
    colorize_depth,
    depth_to_pointcloud,
    export_ply,
    normalize_ir_u8,
    render_pointcloud_isometric,
    render_quad_dashboard,
)
from orbbec_pro.types import (
    DEFAULT_DEPTH_INTRINSICS_640X480,
    DEFAULT_RGB_INTRINSICS_640X480,
    AudioChunk,
    DepthFrame,
    DepthPrecision,
    IRFrame,
    PointCloudData,
    RGBFrame,
    SoundDOA,
    StereoExtrinsics,
    SyncedFrameBundle,
)


def _make_depth_frame(
    depth_mm: np.ndarray,
    precision: DepthPrecision = DepthPrecision.MM_1,
) -> DepthFrame:
    raw = np.clip(depth_mm, 0, 65535).astype(np.uint16)
    return DepthFrame(
        raw=raw,
        depth_mm=depth_mm.astype(np.float32),
        precision=precision,
        timestamp_ns=time.monotonic_ns(),
        device_timestamp_us=123456,
        frame_index=7,
        intrinsics=DEFAULT_DEPTH_INTRINSICS_640X480,
    )


def _make_rgb_frame(bgr: np.ndarray) -> RGBFrame:
    return RGBFrame(
        bgr=bgr.astype(np.uint8),
        timestamp_ns=time.monotonic_ns(),
        frame_index=7,
        intrinsics=DEFAULT_RGB_INTRINSICS_640X480,
    )


def _synthesize_delayed_chirp_chunk(
    delay_us: float,
    sample_rate: int = 16000,
    duration_sec: float = 0.5,
    amp: float = 0.45,
) -> AudioChunk:
    """Create a broadband speech-like multi-chirp stereo signal with exact fractional delay.

    Convention: delay_us > 0 means right mic receives signal earlier than left mic
    (left channel is delayed by +delay_us), corresponding to positive azimuth (right side).
    """
    n = int(round(duration_sec * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate
    tau_sec = delay_us * 1e-6

    def _source(ts: np.ndarray) -> np.ndarray:
        # Broadband pseudo-speech sum of chirps + modulated harmonics inside 300..5500 Hz
        s = np.zeros_like(ts)
        for f0, f1, phase in (
            (320.0, 2600.0, 0.0),
            (700.0, 4200.0, 1.1),
            (1100.0, 5400.0, 2.3),
        ):
            k = (f1 - f0) / duration_sec
            s += np.sin(2.0 * np.pi * (f0 * ts + 0.5 * k * ts * ts) + phase)
        env = 0.55 + 0.45 * np.sin(2.0 * np.pi * 6.0 * ts)
        return env * (s / 3.0)

    # Left sees source(t - tau/2), right sees source(t + tau/2) -> t_left - t_right = +tau
    left = _source(t - 0.5 * tau_sec)
    right = _source(t + 0.5 * tau_sec)

    # Add tiny independent sensor noise (-50 dB) so GCC-PHAT matches realistic array
    rng = np.random.default_rng(123)
    left += 0.002 * rng.standard_normal(n)
    right += 0.002 * rng.standard_normal(n)

    stereo = np.stack([left, right], axis=1)
    samples_i16 = np.clip(stereo * amp * 32767.0, -32767, 32767).astype(np.int16)
    return AudioChunk(
        samples_i16=samples_i16,
        sample_rate=sample_rate,
        timestamp_ns=time.monotonic_ns(),
    )


def test_pinhole_backprojection_center_pixel() -> None:
    depth_mm = np.zeros((480, 640), dtype=np.float32)
    depth_mm[240, 320] = 1000.0
    depth_mm[240, 320 + 57] = 1000.0  # ~100 mm right (fx=570.342)
    depth = _make_depth_frame(depth_mm)

    pc = depth_to_pointcloud(depth, rgb=None, stride=1)
    assert pc.points_xyz_mm.shape == (2, 3)
    assert pc.colors_rgb is None
    assert pc.uv_depth is not None
    np.testing.assert_allclose(pc.points_xyz_mm[0], [0.0, 0.0, 1000.0], atol=1e-3)
    np.testing.assert_array_equal(pc.uv_depth[0], [320, 240])
    expected_x = 57.0 * 1000.0 / DEFAULT_DEPTH_INTRINSICS_640X480.fx
    np.testing.assert_allclose(pc.points_xyz_mm[1], [expected_x, 0.0, 1000.0], atol=1e-3)


def test_stereo_registration_baseline_shift() -> None:
    depth_mm = np.zeros((480, 640), dtype=np.float32)
    depth_mm[240, 320] = 1000.0
    depth = _make_depth_frame(depth_mm)

    # Expected projection of (0, 0, 1000) with t=[-25, 0, 0] onto fx=554.256, cx=320:
    # u_rgb = 320 + 554.256 * (-25) / 1000 = 306.1436 -> 306 (left by ~13.86 px)
    expected_u_shift = DEFAULT_RGB_INTRINSICS_640X480.fx * (-25.0) / 1000.0
    expected_u = int(round(320.0 + expected_u_shift))
    assert expected_u == 306

    rgb_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
    rgb_bgr[240, expected_u] = [10, 120, 240]  # BGR -> RGB should be [240, 120, 10]
    rgb = _make_rgb_frame(rgb_bgr)

    ext = StereoExtrinsics.astra_pro_nominal(baseline_x_mm=-25.0)
    pc = depth_to_pointcloud(depth, rgb=rgb, extrinsics=ext)
    assert pc.colors_rgb is not None
    np.testing.assert_array_equal(pc.colors_rgb[0], [240, 120, 10])

    aligned = align_rgb_to_depth(depth, rgb, extrinsics=ext)
    assert aligned.shape == (480, 640, 3)
    np.testing.assert_array_equal(aligned[240, 320], [10, 120, 240])
    np.testing.assert_array_equal(aligned[0, 0], [0, 0, 0])


def test_colorize_depth_and_normalize_ir() -> None:
    depth_mm = np.zeros((480, 640), dtype=np.float32)
    depth_mm[100, 100] = 500.0   # near -> warm (high R)
    depth_mm[200, 200] = 3900.0  # far -> cool (high B)
    depth = _make_depth_frame(depth_mm)

    colored = colorize_depth(depth, min_mm=400.0, max_mm=4000.0)
    assert colored.shape == (480, 640, 3)
    assert colored.dtype == np.uint8
    np.testing.assert_array_equal(colored[0, 0], [0, 0, 0])  # invalid -> black
    assert int(colored[100, 100, 2]) > int(colored[100, 100, 0])  # near R > B
    assert int(colored[200, 200, 0]) > int(colored[200, 200, 2])  # far B > R

    rng = np.random.default_rng(0)
    ir_data = rng.integers(50, 900, size=(480, 640), dtype=np.uint16)
    ir_data[0, 0] = 0
    ir_data[1, 1] = 65535  # outlier clipped by 99.5%
    ir = IRFrame(
        ir_u16=ir_data,
        laser_enabled=True,
        timestamp_ns=time.monotonic_ns(),
        device_timestamp_us=0,
        frame_index=1,
    )
    ir_u8 = normalize_ir_u8(ir, clahe=True)
    assert ir_u8.shape == (480, 640)
    assert ir_u8.dtype == np.uint8
    assert int(ir_u8.max()) - int(ir_u8.min()) > 180


def test_export_ply_binary_and_ascii_roundtrip(tmp_path: Path) -> None:
    pts = np.array(
        [[0.0, 0.0, 1000.0], [123.5, -45.25, 1500.0], [-50.0, 80.0, 2200.75]],
        dtype=np.float32,
    )
    cols = np.array([[255, 0, 0], [0, 255, 128], [12, 34, 240]], dtype=np.uint8)
    pc = PointCloudData(points_xyz_mm=pts, colors_rgb=cols)

    bin_path = export_ply(pc, tmp_path / "cloud_bin.ply", binary=True)
    raw = bin_path.read_bytes()
    marker = b"end_header\n"
    idx = raw.index(marker)
    header = raw[: idx + len(marker)].decode("ascii")
    assert "format binary_little_endian 1.0" in header
    assert "element vertex 3" in header
    payload = raw[idx + len(marker) :]
    assert len(payload) == 3 * 15
    for i in range(3):
        x, y, z, r, g, b = struct.unpack_from("<fffBBB", payload, i * 15)
        np.testing.assert_allclose([x, y, z], pts[i], atol=1e-4)
        np.testing.assert_array_equal([r, g, b], cols[i])

    ascii_path = export_ply(pc, tmp_path / "cloud_ascii.ply", binary=False)
    lines = ascii_path.read_text(encoding="ascii").splitlines()
    end_idx = lines.index("end_header")
    assert "format ascii 1.0" in "\n".join(lines[:end_idx])
    data_lines = lines[end_idx + 1 :]
    assert len(data_lines) == 3
    for i, line in enumerate(data_lines):
        tokens = line.split()
        np.testing.assert_allclose([float(t) for t in tokens[:3]], pts[i], atol=1e-2)
        np.testing.assert_array_equal([int(t) for t in tokens[3:]], cols[i])


def test_export_ply_speed_300k_points(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n = 307_200
    pts = rng.uniform(-1000, 3000, size=(n, 3)).astype(np.float32)
    pc = PointCloudData(points_xyz_mm=pts, colors_rgb=None)

    t0 = time.perf_counter()
    out = export_ply(pc, tmp_path / "bench_300k.ply", binary=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert out.stat().st_size > n * 15
    assert elapsed_ms < 250.0  # generous CI headroom; typically <20 ms


def test_render_pointcloud_isometric_and_quad_dashboard() -> None:
    h, w = 480, 640
    yy, xx = np.mgrid[0:h, 0:w]
    depth_mm = (1200.0 + 350.0 * np.sin(xx / 45.0) * np.cos(yy / 45.0)).astype(np.float32)
    depth_mm[:30, :] = 0.0
    depth = _make_depth_frame(depth_mm)

    rgb_bgr = np.zeros((h, w, 3), dtype=np.uint8)
    rgb_bgr[:, :, 0] = (xx * 255 // w).astype(np.uint8)
    rgb_bgr[:, :, 1] = (yy * 255 // h).astype(np.uint8)
    rgb_bgr[:, :, 2] = 180
    rgb = _make_rgb_frame(rgb_bgr)

    ir = IRFrame(
        ir_u16=np.clip(depth_mm * 10, 0, 65535).astype(np.uint16),
        laser_enabled=True,
        timestamp_ns=time.monotonic_ns(),
        device_timestamp_us=123456,
        frame_index=7,
    )
    pc = depth_to_pointcloud(depth, rgb=rgb, stride=4)
    iso = render_pointcloud_isometric(pc, width=640, height=480)
    assert iso.shape == (480, 640, 3)
    assert iso.dtype == np.uint8
    assert np.std(iso) > 15.0  # non-flat, non-black render

    doa = SoundDOA(
        azimuth_deg=24.5,
        tdoa_us=68.0,
        confidence=0.82,
        rms_left_dbfs=-28.0,
        rms_right_dbfs=-26.5,
        peak_dbfs=-10.0,
        dominant_freq_hz=840.0,
    )
    bundle_ir = SyncedFrameBundle(depth=depth, rgb=rgb, ir=ir, rgb_depth_skew_ms=3.2)
    dash_ir = render_quad_dashboard(bundle_ir, pc=pc, doa=doa)
    assert dash_ir.shape == (960, 1280, 3)
    assert dash_ir.dtype == np.uint8
    assert np.std(dash_ir) > 25.0

    # Also test fallback Registered RGB-D overlay when ir=None
    bundle_no_ir = SyncedFrameBundle(depth=depth, rgb=rgb, ir=None, rgb_depth_skew_ms=None)
    dash_rgbd = render_quad_dashboard(bundle_no_ir, pc=None, doa=None)
    assert dash_rgbd.shape == (960, 1280, 3)
    assert np.std(dash_rgbd) > 25.0


@pytest.mark.parametrize(
    ("delay_us", "expected_deg"),
    [
        (-120.0, -47.31),
        (0.0, 0.0),
        (120.0, 47.31),
    ],
)
def test_estimate_sound_doa_synthetic_chirp(delay_us: float, expected_deg: float) -> None:
    chunk = _synthesize_delayed_chirp_chunk(delay_us=delay_us, sample_rate=16000, duration_sec=0.5)
    doa = estimate_sound_doa(chunk, mic_spacing_m=0.056, speed_of_sound=343.0)
    assert abs(doa.azimuth_deg - expected_deg) <= 4.0, (
        f"delay={delay_us}us -> got {doa.azimuth_deg:.2f} deg (tdoa {doa.tdoa_us:.2f}us), "
        f"expected {expected_deg:.2f} deg"
    )
    assert abs(doa.tdoa_us - delay_us) <= 10.0
    assert doa.confidence > 0.5
    assert -60.0 < doa.rms_left_dbfs < 0.0
    assert -60.0 < doa.rms_right_dbfs < 0.0
    assert doa.dominant_freq_hz > 150.0


def test_estimate_sound_doa_silence() -> None:
    chunk = AudioChunk(
        samples_i16=np.zeros((8000, 2), dtype=np.int16),
        sample_rate=16000,
        timestamp_ns=time.monotonic_ns(),
    )
    doa = estimate_sound_doa(chunk)
    assert doa.confidence == 0.0
    assert doa.azimuth_deg == 0.0
    assert doa.rms_left_dbfs <= -100.0


def test_live_astra_audio_if_present() -> None:
    dev = discover_astra_audio_device()
    if dev is None:
        pytest.skip("Astra Pro ALSA/CoreAudio device not connected")

    assert "Pro" in dev or "ASTRA" in dev
    assert set_mic_gain_db(20.0, card="Pro") is True

    chunk = capture_audio_chunk(duration_sec=0.25, device=dev, sample_rate=16000)
    assert chunk.samples_i16.shape == (4000, 2)
    assert chunk.samples_i16.dtype == np.int16
    doa = estimate_sound_doa(chunk)
    assert -90.0 <= doa.azimuth_deg <= 90.0
    assert 0.0 <= doa.confidence <= 1.0


def test_align_ir_to_depth_grid_sxga_center_crop() -> None:
    """AUD-10: 1280x1024 SXGA 5:4 IR center-crops [32:992, :] before resizing to 4:3 depth grid."""
    ir_sxga = np.zeros((1024, 1280), dtype=np.uint16)
    # Mark top/bottom 32px crop borders with 999 (must be cropped away!)
    ir_sxga[:32, :] = 999
    ir_sxga[992:, :] = 999
    # Mark exact active 4:3 pixel corresponding to depth (v=100, u=200) -> IR y=[232:234], x=[400:402]
    ir_sxga[232:234, 400:402] = 500

    aligned = align_ir_to_depth_grid(ir_sxga, (480, 640))
    assert aligned.shape == (480, 640)
    assert aligned.dtype == np.uint16
    assert int(aligned[0, :].max()) == 0
    assert int(aligned[-1, :].max()) == 0
    assert int(aligned[100, 200]) == 500

    # Same-shape fast path returns identical array without copy
    same = align_ir_to_depth_grid(aligned, (480, 640))
    assert same is aligned

    # Quarter-VGA 4:3 target (240, 320) also center-crops SXGA
    qvga = align_ir_to_depth_grid(ir_sxga, (240, 320))
    assert qvga.shape == (240, 320)
    assert int(qvga[0, :].max()) == 0


def test_square_pixel_intrinsics_factory_baseline_and_safety_guards() -> None:
    """Verify AUD-05 square-pixel 720p intrinsics, AUD-06 -26.3mm baseline, AUD-03 gain guard, and PEP 562."""
    import math
    import orbbec_pro
    from orbbec_pro.hal import AstraProCamera

    intr_720 = DEFAULT_RGB_INTRINSICS_640X480.scaled_square_pixels(1280, 720)
    assert intr_720.width == 1280 and intr_720.height == 720
    assert intr_720.fx == pytest.approx(intr_720.fy, rel=1e-9)
    assert intr_720.fx == pytest.approx(DEFAULT_RGB_INTRINSICS_640X480.fx * 2.0, rel=1e-9)
    assert intr_720.cx == 640.0 and intr_720.cy == 360.0
    assert intr_720.vfov_rad == pytest.approx(
        2.0 * math.atan(720.0 / (2.0 * intr_720.fy)), rel=1e-9
    )

    ext_default = StereoExtrinsics.astra_pro_nominal()
    assert ext_default.translation_mm[0] == pytest.approx(-26.3)

    # AUD-03 hardware safety bounds on unstarted camera (raised before touching device)
    cam = AstraProCamera(enable_depth=False, enable_rgb=False)
    with pytest.raises(ValueError, match="safe hardware range"):
        cam.set_ir_gain(0)
    with pytest.raises(ValueError, match="safe hardware range"):
        cam.set_ir_gain(128)
    with pytest.raises(ValueError, match="valid hardware range"):
        cam.set_ir_exposure(-1)
    with pytest.raises(ValueError, match="valid hardware range"):
        cam.set_ir_exposure(100001)

    # AUD-15 PEP 562 lazy top-level exports & version
    assert orbbec_pro.__version__ == "0.3.4"
    assert orbbec_pro.AstraProCamera is AstraProCamera
    assert "HDRDepthFusionEngine" in dir(orbbec_pro)
    assert "TabletopGraspPlanner3D" in dir(orbbec_pro)


def test_uvc_lazy_mjpg_decode_idle_and_wake(monkeypatch: pytest.MonkeyPatch) -> None:
    """AUD-04/AUD-09: OrbbecUVCCamera drains via grab() when idle and wakes retrieve() on get_latest()."""
    import cv2
    from orbbec_pro.rgb_uvc import OrbbecUVCCamera

    class _FakeCap:
        def __init__(self) -> None:
            self.grabs = 0
            self.retrieves = 0
            self.released = False

        def isOpened(self) -> bool:
            return True

        def set(self, prop: int, val: float) -> bool:
            return True

        def grab(self) -> bool:
            self.grabs += 1
            time.sleep(0.005)
            return True

        def retrieve(self) -> tuple[bool, np.ndarray]:
            self.retrieves += 1
            frame = np.full((720, 1280, 3), self.retrieves % 255, dtype=np.uint8)
            return True, frame

        def release(self) -> None:
            self.released = True

    fake_cap = _FakeCap()
    monkeypatch.setattr(cv2, "VideoCapture", lambda *args, **kwargs: fake_cap)

    cam = OrbbecUVCCamera(device="/dev/fake-video0", width=1280, height=720, fps=30)
    cam._idle_threshold_ns = 60_000_000  # 60ms for fast deterministic test
    cam.start()
    try:
        # Wait for first frame + enter idle grab-only mode
        time.sleep(0.15)
        grabs_idle_0 = fake_cap.grabs
        retrieves_idle_0 = fake_cap.retrieves
        assert retrieves_idle_0 == 1, f"Expected exactly 1 initial retrieve while idle, got {retrieves_idle_0}"

        # Stay idle for 80ms: grabs keep incrementing, retrieves stay flat!
        time.sleep(0.08)
        assert fake_cap.grabs > grabs_idle_0 + 5
        assert fake_cap.retrieves == retrieves_idle_0

        # Wake via get_latest(): must trigger fresh retrieve() and return square-pixel 720p intrinsics
        frame = cam.get_latest(timeout_ms=500, copy=True)
        assert frame is not None
        assert frame.bgr.shape == (720, 1280, 3)
        assert frame.intrinsics.fx == pytest.approx(frame.intrinsics.fy, rel=1e-9)
        assert fake_cap.retrieves > retrieves_idle_0
    finally:
        cam.stop()
    assert fake_cap.released is True


def test_hal_macos_ps1080_property_fallbacks() -> None:
    """macOS structureio/OpenNI2 (libPS1080.dylib) falls back from OBEXTENSION_ID_* to PS1080/ONI properties."""
    import ctypes
    from orbbec_pro import openni2_bindings as oni
    from orbbec_pro.hal import AstraProCamera

    class _FakePS1080Device:
        def __init__(self) -> None:
            self.is_open = True
            self.props_u64: dict[int, int] = {
                oni.XN_MODULE_PROPERTY_APC_ENABLED: 1,
                oni.XN_MODULE_PROPERTY_EMITTER_STATE: 1,
            }
            self.props_int: dict[int, int] = {}

        def get_property_int(self, prop_id: int) -> int | None:
            # OBEXTENSION_ID_* unsupported on upstream PrimeSense libPS1080.dylib
            return self.props_int.get(prop_id)

        def set_property_int(self, prop_id: int, value: int) -> bool:
            if prop_id in (
                oni.OBEXTENSION_ID_LASER_EN,
                oni.OBEXTENSION_ID_IR_GAIN,
                oni.OBEXTENSION_ID_IR_EXP,
            ):
                return False
            self.props_int[prop_id] = int(value)
            return True

        def get_property_uint64(self, prop_id: int) -> int | None:
            return self.props_u64.get(prop_id)

        def set_property_uint64(self, prop_id: int, value: int) -> bool:
            self.props_u64[prop_id] = int(value)
            return True

        def close(self) -> None:
            self.is_open = False

    class _FakeStreamWithProps:
        def __init__(self) -> None:
            self.props: dict[int, int] = {
                oni.ONI_STREAM_PROPERTY_GAIN: 40,
                oni.ONI_STREAM_PROPERTY_EXPOSURE: 1200,
            }

        def get_property_int(self, prop_id: int) -> int | None:
            return self.props.get(prop_id)

        def set_property_int(self, prop_id: int, value: int) -> bool:
            self.props[prop_id] = int(value)
            return True

    # 1) Standard fallback through stream get_property_int / set_property_int
    cam = AstraProCamera(enable_depth=False, enable_rgb=False, enable_ir=True)
    dev = _FakePS1080Device()
    ir_stream = _FakeStreamWithProps()
    cam._device = dev  # type: ignore[assignment]
    cam._ir_stream = ir_stream  # type: ignore[assignment]

    assert cam.get_laser() is True
    assert cam.set_laser(False) is True
    assert dev.props_u64[oni.XN_MODULE_PROPERTY_APC_ENABLED] == 0
    assert dev.props_u64[oni.XN_MODULE_PROPERTY_EMITTER_STATE] == 0
    assert cam.get_laser() is False

    assert cam.get_ir_gain() == 40
    assert cam.set_ir_gain(88) is True
    assert ir_stream.props[oni.ONI_STREAM_PROPERTY_GAIN] == 88
    assert cam.get_ir_gain() == 88

    assert cam.get_ir_exposure() == 1200
    assert cam.set_ir_exposure(3400) is True
    assert ir_stream.props[oni.ONI_STREAM_PROPERTY_EXPOSURE] == 3400
    assert cam.get_ir_exposure() == 3400

    # stop() restores laser via XN_MODULE_PROPERTY_EMITTER_STATE when OBEXTENSION_ID_LASER_EN fails
    cam._ir_stream = None
    cam.stop()
    assert dev.props_u64[oni.XN_MODULE_PROPERTY_APC_ENABLED] == 1
    assert dev.props_u64[oni.XN_MODULE_PROPERTY_EMITTER_STATE] == 1
    assert dev.is_open is False

    # 2) Fallback through real OpenNI2Stream C ABI shape (_rt.lib.oniStream{Get,Set}Property)
    backing: dict[int, int] = {
        oni.ONI_STREAM_PROPERTY_GAIN: 55,
        oni.ONI_STREAM_PROPERTY_EXPOSURE: 900,
    }

    class _FakeLib:
        def oniStreamGetProperty(self, _h: Any, prop_id: int, ptr: Any, _sz: Any) -> int:
            if prop_id not in backing:
                return oni.ONI_STATUS_NOT_SUPPORTED
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_int)).contents.value = backing[prop_id]
            return oni.ONI_STATUS_OK

        def oniStreamSetProperty(self, _h: Any, prop_id: int, ptr: Any, _sz: int) -> int:
            backing[prop_id] = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_int)).contents.value
            return oni.ONI_STATUS_OK

    class _FakeRT:
        lib = _FakeLib()

    class _RealShapedStream:
        _rt = _FakeRT()
        is_valid = True

        def _require_handle(self) -> ctypes.c_void_p:
            return ctypes.c_void_p(0x1234)

    cam2 = AstraProCamera(enable_depth=False, enable_rgb=False, enable_ir=True)
    cam2._device = _FakePS1080Device()  # type: ignore[assignment]
    cam2._ir_stream = _RealShapedStream()  # type: ignore[assignment]

    assert cam2.get_ir_gain() == 55
    assert cam2.set_ir_gain(72) is True
    assert backing[oni.ONI_STREAM_PROPERTY_GAIN] == 72
    assert cam2.get_ir_exposure() == 900
    assert cam2.set_ir_exposure(2100) is True
    assert backing[oni.ONI_STREAM_PROPERTY_EXPOSURE] == 2100
