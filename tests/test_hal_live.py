"""Live hardware integration tests for Orbbec Astra Pro HAL (2bc5:0403 + 2bc5:0501)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from orbbec_pro.hal import AstraProCamera
from orbbec_pro.types import DepthPrecision


def _has_orbbec_depth_usb() -> bool:
    """Return True if an Orbbec Astra Pro depth device (2bc5:0403) is attached."""
    sys_usb = Path("/sys/bus/usb/devices")
    if sys_usb.is_dir():
        for dev_dir in sys_usb.iterdir():
            vid_file = dev_dir / "idVendor"
            pid_file = dev_dir / "idProduct"
            if vid_file.is_file() and pid_file.is_file():
                try:
                    vid = vid_file.read_text(encoding="utf-8", errors="ignore").strip().lower()
                    pid = pid_file.read_text(encoding="utf-8", errors="ignore").strip().lower()
                    if vid == "2bc5" and pid == "0403":
                        return True
                except OSError:
                    continue
        return False

    # Non-Linux fallback (e.g. macOS CI)
    if sys.platform == "darwin":
        try:
            proc = subprocess.run(
                ["ioreg", "-p", "IOUSB", "-l"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            return "11205" in proc.stdout and "1027" in proc.stdout
        except (OSError, subprocess.SubprocessError):
            return False
    return False


requires_live_astra_pro = pytest.mark.skipif(
    not _has_orbbec_depth_usb(),
    reason="No Orbbec Astra Pro (2bc5:0403) connected on this host",
)


def _center_median_depth_mm(depth_mm: np.ndarray, patch_radius: int = 40) -> float:
    h, w = depth_mm.shape
    cy, cx = h // 2, w // 2
    patch = depth_mm[cy - patch_radius : cy + patch_radius, cx - patch_radius : cx + patch_radius]
    valid = patch[patch > 0.0]
    if valid.size == 0:
        valid = depth_mm[depth_mm > 0.0]
    assert valid.size > 0, "No valid depth pixels found"
    return float(np.median(valid))


def _high_freq_speckle_energy(ir_u16: np.ndarray) -> float:
    """Compute mean absolute local spatial gradient as a laser speckle energy metric."""
    f = ir_u16.astype(np.float32)
    gx = np.abs(np.diff(f, axis=1)).mean()
    gy = np.abs(np.diff(f, axis=0)).mean()
    return float(0.5 * (gx + gy))


@requires_live_astra_pro
def test_live_telemetry_identity() -> None:
    """Verify live telemetry reads serial number, VID/PID, firmware, and RGB path."""
    with AstraProCamera(width=640, height=480, fps=30, enable_rgb=True) as cam:
        tel = cam.get_telemetry()
        print(
            f"\n[Telemetry] vendor={tel.vendor!r} name={tel.name!r} "
            f"sn={tel.serial_number!r} fw={tel.firmware_version!r} "
            f"vid=0x{tel.usb_vid:04x} pid=0x{tel.usb_pid:04x} "
            f"rgb={tel.rgb_device_path!r} alsa={tel.audio_alsa_device!r} "
            f"ldp={tel.ldp_enabled} ir_gain={tel.ir_gain} ir_exp={tel.ir_exposure}"
        )
        assert tel.serial_number != "", "Serial number must be non-empty"
        assert tel.usb_vid == 0x2BC5
        assert tel.usb_pid == 0x0403
        assert tel.rgb_device_path is not None
        if Path("/dev/orbbec-rgb-0").exists():
            assert tel.rgb_device_path == "/dev/orbbec-rgb-0"
        assert tel.firmware_version != ""


@requires_live_astra_pro
def test_live_synced_rgb_and_dynamic_depth_precision() -> None:
    """Verify synchronized RGB + 100um Depth and dynamic switch to 1mm Depth consistency."""
    with AstraProCamera(
        width=640,
        height=480,
        fps=30,
        rgb_width=640,
        rgb_height=480,
        precision=DepthPrecision.UM_100,
        enable_depth=True,
        enable_rgb=True,
    ) as cam:
        # Warm up a few frames for AEC/AGC stability
        bundle_100um = None
        for _ in range(5):
            bundle_100um = cam.read_synced(timeout_ms=2000)

        assert bundle_100um is not None
        assert bundle_100um.rgb is not None
        assert bundle_100um.rgb.bgr.shape in ((480, 640, 3), (720, 1280, 3))
        assert bundle_100um.rgb.bgr.dtype == np.uint8
        assert bundle_100um.rgb_depth_skew_ms is not None

        d100 = bundle_100um.depth
        assert d100.precision == DepthPrecision.UM_100
        assert d100.raw.shape == (480, 640)
        assert d100.raw.dtype == np.uint16
        assert d100.depth_mm.dtype == np.float32
        assert d100.valid_ratio > 0.4, f"Expected valid_ratio > 0.4, got {d100.valid_ratio:.3f}"

        valid_100 = d100.depth_mm[d100.valid_mask]
        med_all_100 = float(np.median(valid_100))
        assert 300.0 <= med_all_100 <= 6000.0, f"Unexpected 100um median depth: {med_all_100:.1f} mm"
        center_100_mm = _center_median_depth_mm(d100.depth_mm)

        # Dynamically switch to 1mm precision on the live stream
        cam.set_precision(DepthPrecision.MM_1)
        bundle_1mm = None
        for _ in range(5):
            bundle_1mm = cam.read_synced(timeout_ms=2000)

        assert bundle_1mm is not None
        d1 = bundle_1mm.depth
        assert d1.precision == DepthPrecision.MM_1
        assert d1.valid_ratio > 0.4, f"Expected valid_ratio > 0.4 in 1mm mode, got {d1.valid_ratio:.3f}"
        # Compare across all mutually valid pixels within 100um's non-wrapping uint16 ceiling (<6553.5 mm)
        overlap = (d100.depth_mm >= 350.0) & (d1.depth_mm >= 350.0) & (d1.depth_mm <= 6000.0)
        assert int(np.count_nonzero(overlap)) > 5000, "Insufficient overlapping <6.0m pixels to compare"
        med_100_mm = float(np.median(d100.depth_mm[overlap]))
        med_1_mm = float(np.median(d1.depth_mm[overlap]))
        pixel_mad_mm = float(np.median(np.abs(d100.depth_mm[overlap] - d1.depth_mm[overlap])))

        print(
            f"\n[Depth Precision] 100um valid={d100.valid_ratio:.3f} med={med_100_mm:.1f}mm "
            f"| 1mm valid={d1.valid_ratio:.3f} med={med_1_mm:.1f}mm "
            f"| pixel_MAD={pixel_mad_mm:.2f}mm | rgb_skew={bundle_100um.rgb_depth_skew_ms:.2f}ms"
        )
        assert pixel_mad_mm <= 25.0, (
            f"100um ({med_100_mm:.1f}mm) vs 1mm ({med_1_mm:.1f}mm) pixel MAD={pixel_mad_mm:.1f}mm > 25mm"
        )


@requires_live_astra_pro
def test_live_active_vs_passive_ir_and_clean_release() -> None:
    """Verify Active vs Passive 850nm IR laser toggle physically alters speckle statistics."""
    with AstraProCamera(
        width=640,
        height=480,
        fps=30,
        enable_depth=True,
        enable_rgb=False,
        enable_ir=False,
    ) as cam:
        active_ir, passive_ir = cam.capture_active_vs_passive_ir(settle_frames=8)

        assert active_ir.laser_enabled is True
        assert passive_ir.laser_enabled is False
        assert active_ir.ir_u16.dtype == np.uint16
        assert passive_ir.ir_u16.dtype == np.uint16
        assert active_ir.ir_u16.shape == (480, 640)
        assert passive_ir.ir_u16.shape == (480, 640)

        import cv2

        active_grad = _high_freq_speckle_energy(active_ir.ir_u16)
        passive_grad = _high_freq_speckle_energy(passive_ir.ir_u16)
        act_f = active_ir.ir_u16.astype(np.float32)
        pas_f = passive_ir.ir_u16.astype(np.float32)
        # High-pass speckle std removes low-frequency room/window daylight illumination shading
        active_hp_std = float((act_f - cv2.GaussianBlur(act_f, (7, 7), 1.5)).std())
        passive_hp_std = float((pas_f - cv2.GaussianBlur(pas_f, (7, 7), 1.5)).std())

        print(
            f"\n[Active vs Passive IR] Active(laser=ON): grad={active_grad:.2f}, hp_std={active_hp_std:.2f}, "
            f"mean={act_f.mean():.2f} | "
            f"Passive(laser=OFF): grad={passive_grad:.2f}, hp_std={passive_hp_std:.2f}, "
            f"mean={pas_f.mean():.2f} | ratio={active_grad / max(passive_grad, 1e-6):.1f}x"
        )

        # Active laser speckle must have dramatically higher local spatial gradient & high-pass variance
        assert active_grad > passive_grad * 3.0, (
            f"Expected active speckle gradient ({active_grad:.2f}) >> passive ({passive_grad:.2f})"
        )
        assert active_hp_std > passive_hp_std * 2.0, (
            f"Expected active high-pass speckle std ({active_hp_std:.2f}) >> passive ({passive_hp_std:.2f})"
        )

        # Verify laser was restored ON and Depth stream still works seamlessly
        assert cam.get_laser() is True
        post_bundle = cam.read_synced(timeout_ms=2000)
        assert post_bundle.depth.valid_ratio > 0.4, (
            f"Depth stream did not recover after active/passive IR capture: "
            f"valid_ratio={post_bundle.depth.valid_ratio:.3f}"
        )

    # Verify USB interface 0 was cleanly released by opening a fresh session immediately
    with AstraProCamera(width=640, height=480, fps=30, enable_depth=True, enable_rgb=False) as cam2:
        b2 = cam2.read_synced(timeout_ms=2000)
        assert b2.depth.valid_ratio > 0.4
