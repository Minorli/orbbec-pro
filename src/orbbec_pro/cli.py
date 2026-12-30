"""Unified CLI for Orbbec Astra Pro HAL, calibration, perception, and 3D Web Studio."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import re
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np

from orbbec_pro.types import DepthPrecision, IRFrame, SoundDOA


ORBBEC_TARGET_USB_IDS = {
    (0x2BC5, 0x0403): "Orbbec Astra Pro Depth/IR + Stereo 16kHz Mic Array (OpenNI2 / UAC)",
    (0x2BC5, 0x0501): "Orbbec Astra Pro HD RGB Camera (UVC 1.00)",
}

_MACOS_USB_ROLE_MAP = {
    ("05e3", "0608"): "Internal Genesys USB 2.0 Hub",
    ("2bc5", "0403"): "Astra Pro 3D Depth/IR + UAC Mic",
    ("2bc5", "0501"): "Astra Pro UVC 720p RGB",
}

_HEX_USB_ID_RE = re.compile(r"0x([0-9a-fA-F]{1,4})\b")


def _to_jsonable(obj: Any) -> Any:
    """Recursively convert dataclasses, enums, paths, and numpy values to JSON-safe types."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return None if not np.isfinite(val) else val
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if hasattr(obj, "value"):
        return _to_jsonable(obj.value)
    return str(obj)


def _depth_stats(depth_mm: np.ndarray) -> dict[str, Any]:
    """Compute summary statistics for a metric depth map in millimeters."""
    h, w = depth_mm.shape[:2]
    valid = depth_mm[depth_mm > 0.0]
    cy, cx = h // 2, w // 2
    patch = depth_mm[max(0, cy - 8) : min(h, cy + 9), max(0, cx - 8) : min(w, cx + 9)]
    patch_valid = patch[patch > 0.0]
    if valid.size == 0:
        return {
            "width": int(w),
            "height": int(h),
            "valid_pixels": 0,
            "valid_ratio": 0.0,
            "center_mm": None,
            "min_mm": None,
            "p10_mm": None,
            "median_mm": None,
            "p90_mm": None,
            "max_mm": None,
        }
    return {
        "width": int(w),
        "height": int(h),
        "valid_pixels": int(valid.size),
        "valid_ratio": round(float(valid.size) / float(depth_mm.size), 4),
        "center_mm": round(float(np.median(patch_valid)), 2) if patch_valid.size > 0 else None,
        "min_mm": round(float(np.min(valid)), 2),
        "p10_mm": round(float(np.percentile(valid, 10)), 2),
        "median_mm": round(float(np.median(valid)), 2),
        "p90_mm": round(float(np.percentile(valid, 90)), 2),
        "max_mm": round(float(np.max(valid)), 2),
    }


def _compute_speckle_metrics(ir_u16: np.ndarray) -> dict[str, float]:
    """Compute quantitative speckle contrast (std/mean) and Laplacian high-frequency energy."""
    import cv2

    arr = ir_u16.astype(np.float64)
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr))
    contrast = std_val / mean_val if mean_val > 1e-6 else 0.0
    lap = cv2.Laplacian(arr, cv2.CV_64F)
    lap_energy = float(np.mean(lap * lap))
    return {
        "mean_intensity": round(mean_val, 3),
        "std_intensity": round(std_val, 3),
        "min_intensity": round(float(np.min(arr)), 1),
        "max_intensity": round(float(np.max(arr)), 1),
        "p95_intensity": round(float(np.percentile(arr, 95)), 1),
        "speckle_contrast": round(contrast, 5),
        "laplacian_energy": round(lap_energy, 3),
    }


def _build_ir_comparison_image(
    active_ir: IRFrame,
    passive_ir: IRFrame,
    active_metrics: dict[str, float],
    passive_metrics: dict[str, float],
) -> np.ndarray:
    """Create a labeled side-by-side BGR image comparing Active Speckle vs Passive NIR."""
    import cv2
    from orbbec_pro.pointcloud import normalize_ir_u8

    act_bgr = cv2.cvtColor(normalize_ir_u8(active_ir, clahe=True), cv2.COLOR_GRAY2BGR)
    pas_bgr = cv2.cvtColor(normalize_ir_u8(passive_ir, clahe=True), cv2.COLOR_GRAY2BGR)
    h, w = act_bgr.shape[:2]
    if pas_bgr.shape[:2] != (h, w):
        pas_bgr = cv2.resize(pas_bgr, (w, h), interpolation=cv2.INTER_AREA)

    for img, label, color, metrics in (
        (act_bgr, "ACTIVE 850nm SPECKLE (LASER=ON)", (60, 235, 160), active_metrics),
        (pas_bgr, "PASSIVE NIR (LASER=OFF)", (100, 180, 255), passive_metrics),
    ):
        cv2.rectangle(img, (0, 0), (w, 54), (16, 20, 28), -1)
        cv2.putText(img, label, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2, cv2.LINE_AA)
        cv2.putText(
            img,
            f"std/mean={metrics['speckle_contrast']:.4f}  lapE={metrics['laplacian_energy']:.1f}",
            (12, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (225, 235, 245),
            1,
            cv2.LINE_AA,
        )

    divider = np.full((h, 4, 3), (45, 55, 72), dtype=np.uint8)
    return np.hstack([act_bgr, divider, pas_bgr])


def _scan_linux_usb_orbbec() -> list[dict[str, Any]]:
    """Inspect /sys/bus/usb/devices for Orbbec Astra Pro VID:PID devices and permissions."""
    found: list[dict[str, Any]] = []
    usb_root = Path("/sys/bus/usb/devices")
    if not usb_root.exists():
        return found

    for dev_dir in sorted(usb_root.iterdir()):
        vid_file = dev_dir / "idVendor"
        pid_file = dev_dir / "idProduct"
        if not (vid_file.exists() and pid_file.exists()):
            continue
        try:
            vid = int(vid_file.read_text(encoding="utf-8").strip(), 16)
            pid = int(pid_file.read_text(encoding="utf-8").strip(), 16)
        except (OSError, ValueError):
            continue
        if (vid, pid) not in ORBBEC_TARGET_USB_IDS:
            continue

        busnum = None
        devnum = None
        dev_node = None
        writable = None
        try:
            busnum = int((dev_dir / "busnum").read_text(encoding="utf-8").strip())
            devnum = int((dev_dir / "devnum").read_text(encoding="utf-8").strip())
            candidate = Path(f"/dev/bus/usb/{busnum:03d}/{devnum:03d}")
            dev_node = str(candidate)
            if candidate.exists():
                writable = os.access(candidate, os.R_OK | os.W_OK)
        except (OSError, ValueError):
            pass

        product = None
        try:
            product = (dev_dir / "product").read_text(encoding="utf-8").strip()
        except OSError:
            pass

        found.append(
            {
                "vid_pid": f"{vid:04x}:{pid:04x}",
                "role": ORBBEC_TARGET_USB_IDS[(vid, pid)],
                "product": product,
                "sysfs_path": str(dev_dir),
                "dev_node": dev_node,
                "rw_accessible": writable,
            }
        )
    return found


def _scan_rgb_devices() -> list[dict[str, str]]:
    """Discover likely Orbbec/UVC video devices on Linux."""
    results: list[dict[str, str]] = []
    v4l_root = Path("/sys/class/video4linux")
    if not v4l_root.exists():
        return results

    for entry in sorted(v4l_root.iterdir()):
        if not entry.name.startswith("video"):
            continue
        name = ""
        try:
            name = (entry / "name").read_text(encoding="utf-8").strip()
        except OSError:
            pass
        is_orbbec = any(tok in name.lower() for tok in ("orbbec", "astra", "rgb"))
        results.append(
            {
                "path": f"/dev/{entry.name}",
                "name": name,
                "likely_orbbec": str(is_orbbec).lower(),
            }
        )
    return results


def _extract_hex_usb_id(raw: Any) -> str | None:
    """Extract a zero-padded 4-digit lowercase hex VID/PID from system_profiler output."""
    if raw is None:
        return None
    m = _HEX_USB_ID_RE.search(str(raw))
    if not m:
        return None
    return f"{int(m.group(1), 16):04x}"


def _parse_macos_spusb_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Recursively walk SPUSBDataType JSON _items trees for Orbbec & internal 05e3:0608 hub."""
    found: list[dict[str, Any]] = []

    def _walk(nodes: list[Any]) -> None:
        for item in nodes:
            if not isinstance(item, dict):
                continue
            vid = _extract_hex_usb_id(item.get("vendor_id"))
            pid = _extract_hex_usb_id(item.get("product_id"))
            if vid is not None and pid is not None and (vid, pid) in _MACOS_USB_ROLE_MAP:
                location_id = str(item.get("location_id") or "").strip()
                found.append(
                    {
                        "vid_pid": f"{vid}:{pid}",
                        "role": _MACOS_USB_ROLE_MAP[(vid, pid)],
                        "dev_node": location_id or "IOUSB",
                        "rw_accessible": True,
                    }
                )
            children = item.get("_items")
            if isinstance(children, list):
                _walk(children)

    _walk(items)
    return found


def _scan_macos_usb_orbbec() -> list[dict[str, Any]]:
    """Inspect macOS USB topology via system_profiler SPUSBDataType -json."""
    try:
        proc = subprocess.run(
            ["system_profiler", "SPUSBDataType", "-json"],
            capture_output=True,
            text=True,
            timeout=6,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return []
    items = payload.get("SPUSBDataType")
    if not isinstance(items, list):
        return []
    return _parse_macos_spusb_items(items)


def _scan_macos_rgb_devices() -> list[dict[str, str]]:
    """Discover cameras on macOS via system_profiler SPCameraDataType -json."""
    try:
        proc = subprocess.run(
            ["system_profiler", "SPCameraDataType", "-json"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return []
    cameras = payload.get("SPCameraDataType")
    if not isinstance(cameras, list):
        return []
    results: list[dict[str, str]] = []
    for idx, entry in enumerate(cameras):
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("_name") or "")
        low = name.lower()
        mid = f"{entry.get('spcamera_model-id') or ''} {entry.get('spcamera_unique-id') or ''}".lower()
        likely = "astra" in low or "orbbec" in low or ("2bc5" in mid and "0501" in mid)
        results.append(
            {
                "path": f"avfoundation:{idx}",
                "name": name,
                "likely_orbbec": "true" if likely else "false",
            }
        )
    return results


def _render_ascii_doa(doa: SoundDOA) -> str:
    """Format an ASCII semicircular azimuth compass and dBFS meters for dual-mic DOA."""
    width = 37  # maps [-90, +90] -> [0, 36]
    az = max(-90.0, min(90.0, float(doa.azimuth_deg)))
    idx = int(round((az + 90.0) / 180.0 * (width - 1)))
    bar = ["-"] * width
    bar[width // 2] = "|"
    bar[idx] = "^"
    compass = "".join(bar)

    def _meter(dbfs: float) -> str:
        # Map [-60, 0] dBFS to 0..24 blocks
        norm = max(0.0, min(1.0, (float(dbfs) + 60.0) / 60.0))
        filled = int(round(norm * 24))
        return "#" * filled + "." * (24 - filled)

    lines = [
        f"  Azimuth : {doa.azimuth_deg:+6.1f} deg   (TDOA: {doa.tdoa_us:+.1f} us, conf: {doa.confidence:.2f})",
        f"  Compass : -90 [{compass}] +90",
        f"  Left  CH: [{_meter(doa.rms_left_dbfs)}] {doa.rms_left_dbfs:6.1f} dBFS",
        f"  Right CH: [{_meter(doa.rms_right_dbfs)}] {doa.rms_right_dbfs:6.1f} dBFS",
        f"  Peak    : {doa.peak_dbfs:6.1f} dBFS   Dominant freq: {doa.dominant_freq_hz:7.1f} Hz",
    ]
    return "\n".join(lines)


def _save_stereo_wav(path: Path, samples_i16: np.ndarray, sample_rate: int) -> None:
    """Write an (N, 2) int16 PCM numpy array as a stereo WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.ascontiguousarray(samples_i16, dtype="<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2 if pcm.ndim == 2 and pcm.shape[1] == 2 else 1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())


def _cmd_doctor(args: argparse.Namespace) -> int:
    report: dict[str, Any] = {
        "os": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "openni2_dir": None,
        "openni2_ok": False,
        "usb_devices": [],
        "rgb_devices": [],
        "audio_device": None,
        "telemetry": None,
        "errors": [],
    }

    try:
        from orbbec_pro.hal import find_openni2_dir

        oni_dir = find_openni2_dir()
        report["openni2_dir"] = str(oni_dir) if oni_dir is not None else None
        report["openni2_ok"] = oni_dir is not None
    except Exception as exc:
        report["errors"].append(f"openni2 check: {exc}")

    if report["os"] == "Linux":
        report["usb_devices"] = _scan_linux_usb_orbbec()
        report["rgb_devices"] = _scan_rgb_devices()
    elif report["os"] == "Darwin":
        report["usb_devices"] = _scan_macos_usb_orbbec()
        report["rgb_devices"] = _scan_macos_rgb_devices()
        found_ids = {str(d.get("vid_pid", "")).lower() for d in report["usb_devices"]}
        has_hub_or_orbbec = ("05e3:0608" in found_ids) or any(
            vp.startswith("2bc5:") for vp in found_ids
        )
        has_depth = "2bc5:0403" in found_ids
        has_rgb_usb = "2bc5:0501" in found_ids
        has_rgb_cam = any(v.get("likely_orbbec") == "true" for v in report["rgb_devices"])
        if not has_hub_or_orbbec:
            report["errors"].append(
                "No Orbbec USB 2.0 device detected on macOS. Note (Intel Hackintosh / OpenCore): "
                "Astra Pro is a pure USB 2.0 High-Speed (480 Mbps) device behind an internal "
                "05e3:0608 hub with NO SuperSpeed pins — ensure the physical port has its HSxx "
                "(USB 2.0) companion personality mapped in USBMap.kext / UTBMap.kext "
                "(not SSxx-only under the 15-port XHCI limit)."
            )
        elif has_depth and (not has_rgb_usb or not has_rgb_cam):
            report["errors"].append(
                "Orbbec Depth/IR (2bc5:0403) detected on macOS, but UVC RGB (2bc5:0501) is "
                "missing from USB/camera enumeration. Check macOS System Settings -> Privacy & "
                "Security -> Camera TCC permission for Terminal/iTerm2 and ensure sufficient "
                "USB 5V power budget."
            )

    try:
        from orbbec_pro.audio_array import discover_astra_audio_device

        dev = discover_astra_audio_device()
        report["audio_device"] = _to_jsonable(dev)
    except Exception as exc:
        report["errors"].append(f"audio discovery: {exc}")

    if not args.no_open:
        try:
            from orbbec_pro.hal import AstraProCamera

            with AstraProCamera(enable_depth=True, enable_rgb=True, enable_ir=False) as cam:
                report["telemetry"] = _to_jsonable(cam.get_telemetry())
        except Exception as exc:
            report["errors"].append(f"camera open: {exc}")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("=== Orbbec Astra Pro Doctor ===")
        print(f"OS / Python   : {report['os']} {report['release']} ({report['machine']}) | Python {report['python']}")
        print(f"OpenNI2 Dir   : {report['openni2_dir'] or 'NOT FOUND'}")
        print(f"Audio Mic Arr : {report['audio_device'] or 'NOT FOUND'}")
        if report["usb_devices"]:
            print("USB Devices   :")
            for d in report["usb_devices"]:
                perm = (
                    "RW OK"
                    if d["rw_accessible"] is True
                    else ("NO RW PERMISSION (check udev)" if d["rw_accessible"] is False else "unknown")
                )
                print(f"  - {d['vid_pid']}  {d['role']}  [{d['dev_node']}]  {perm}")
        elif report["os"] in ("Linux", "Darwin"):
            print("USB Devices   : None matching 2bc5:0403 / 2bc5:0501")
        if report["rgb_devices"]:
            orbbec_v = [v for v in report["rgb_devices"] if v["likely_orbbec"] == "true"]
            shown = orbbec_v if orbbec_v else report["rgb_devices"][:4]
            print("Video Devices :")
            for v in shown:
                print(f"  - {v['path']}  ({v['name']})")
        if report["telemetry"] is not None:
            print("Telemetry     :")
            print(json.dumps(report["telemetry"], indent=2))
        elif args.no_open:
            print("Telemetry     : skipped (--no-open)")
        if report["errors"]:
            print("Warnings/Errors:")
            for err in report["errors"]:
                print(f"  ! {err}")

    return 0


def _cmd_capture_all(args: argparse.Namespace) -> int:
    import cv2
    from orbbec_pro.hal import AstraProCamera
    from orbbec_pro.pointcloud import (
        align_rgb_to_depth,
        colorize_depth,
        depth_to_pointcloud,
        export_ply,
        render_pointcloud_isometric,
        render_quad_dashboard,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    precision = DepthPrecision(args.precision)

    with AstraProCamera(precision=precision, enable_depth=True, enable_rgb=True) as cam:
        bundle = None
        for _ in range(max(1, int(args.warmup))):
            bundle = cam.read_synced()
        assert bundle is not None
        telemetry = cam.get_telemetry()
        extrinsics = getattr(cam, "extrinsics", None)

    doa = None
    audio_error = None
    try:
        from orbbec_pro.audio_array import capture_audio_chunk, estimate_sound_doa

        chunk = capture_audio_chunk(0.8)
        doa = estimate_sound_doa(chunk)
    except Exception as exc:
        audio_error = str(exc)

    depth_vis = colorize_depth(bundle.depth, min_mm=400.0, max_mm=4000.0)
    cv2.imwrite(str(out_dir / "depth_turbo.png"), depth_vis)

    if bundle.rgb is not None:
        cv2.imwrite(str(out_dir / "rgb.png"), bundle.rgb.bgr)
        aligned_rgb = align_rgb_to_depth(bundle.depth, bundle.rgb, extrinsics=extrinsics)
        cv2.imwrite(str(out_dir / "rgbd_aligned.png"), aligned_rgb)

    pc = depth_to_pointcloud(bundle.depth, rgb=bundle.rgb, extrinsics=extrinsics, stride=1)
    ply_path = export_ply(pc, out_dir / "pointcloud.ply", binary=True)
    iso_img = render_pointcloud_isometric(pc, width=640, height=480)
    cv2.imwrite(str(out_dir / "pointcloud_3d.png"), iso_img)

    dash = render_quad_dashboard(
        bundle,
        pc=pc,
        doa=doa,
        title=f"Orbbec Astra Pro | {precision.value}",
    )
    cv2.imwrite(str(out_dir / "dashboard.png"), dash)

    stats = _depth_stats(bundle.depth.depth_mm)
    report = {
        "precision": precision.value,
        "warmup_frames": int(args.warmup),
        "depth_stats": stats,
        "depth_intrinsics": _to_jsonable(bundle.depth.intrinsics),
        "rgb_intrinsics": _to_jsonable(bundle.rgb.intrinsics) if bundle.rgb is not None else None,
        "rgb_depth_skew_ms": bundle.rgb_depth_skew_ms,
        "point_count": int(pc.points_xyz_mm.shape[0]),
        "ply_path": str(ply_path),
        "audio_doa": _to_jsonable(doa),
        "audio_error": audio_error,
        "telemetry": _to_jsonable(telemetry),
    }
    report_path = out_dir / "capture_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Saved multi-sensor capture to {out_dir.resolve()}:")
    print(f"  - depth_turbo.png, pointcloud.ply ({report['point_count']} pts), pointcloud_3d.png, dashboard.png")
    if bundle.rgb is not None:
        print("  - rgb.png, rgbd_aligned.png")
    print(f"  - capture_report.json  (center={stats['center_mm']} mm, valid={stats['valid_ratio'] * 100:.1f}%)")
    if doa is not None:
        print(_render_ascii_doa(doa))
    elif audio_error:
        print(f"  (audio capture skipped: {audio_error})")
    return 0


def _cmd_laser_ir_compare(args: argparse.Namespace) -> int:
    import cv2
    from orbbec_pro.hal import AstraProCamera
    from orbbec_pro.pointcloud import normalize_ir_u8

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with AstraProCamera(enable_depth=False, enable_rgb=False, enable_ir=True) as cam:
        active_ir, passive_ir = cam.capture_active_vs_passive_ir()

    act_u8 = normalize_ir_u8(active_ir, clahe=True)
    pas_u8 = normalize_ir_u8(passive_ir, clahe=True)
    act_metrics = _compute_speckle_metrics(active_ir.ir_u16)
    pas_metrics = _compute_speckle_metrics(passive_ir.ir_u16)
    comp_bgr = _build_ir_comparison_image(active_ir, passive_ir, act_metrics, pas_metrics)

    cv2.imwrite(str(out_dir / "ir_active_speckle.png"), act_u8)
    cv2.imwrite(str(out_dir / "ir_passive_nir.png"), pas_u8)
    cv2.imwrite(str(out_dir / "ir_laser_comparison.png"), comp_bgr)

    report = {
        "active_laser_on": act_metrics,
        "passive_laser_off": pas_metrics,
        "speckle_contrast_ratio": round(
            act_metrics["speckle_contrast"] / max(pas_metrics["speckle_contrast"], 1e-6), 3
        ),
        "laplacian_energy_ratio": round(
            act_metrics["laplacian_energy"] / max(pas_metrics["laplacian_energy"], 1e-6), 3
        ),
    }
    (out_dir / "ir_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Saved IR Laser comparison to {out_dir.resolve()}:")
    print(f"  LASER=ON  : std/mean={act_metrics['speckle_contrast']:.5f}  lapE={act_metrics['laplacian_energy']:.2f}")
    print(f"  LASER=OFF : std/mean={pas_metrics['speckle_contrast']:.5f}  lapE={pas_metrics['laplacian_energy']:.2f}")
    print(f"  Ratios    : contrast={report['speckle_contrast_ratio']}x  lapE={report['laplacian_energy_ratio']}x")
    return 0


def _cmd_pointcloud(args: argparse.Namespace) -> int:
    import cv2
    from orbbec_pro.hal import AstraProCamera
    from orbbec_pro.pointcloud import depth_to_pointcloud, export_ply, render_pointcloud_isometric

    out_path = Path(args.out)
    preview_path = Path(args.preview) if args.preview else None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    precision = DepthPrecision(args.precision)

    with AstraProCamera(precision=precision, enable_depth=True, enable_rgb=True) as cam:
        bundle = None
        for _ in range(5):
            bundle = cam.read_synced()
        assert bundle is not None
        extrinsics = getattr(cam, "extrinsics", None)

    pc = depth_to_pointcloud(bundle.depth, rgb=bundle.rgb, extrinsics=extrinsics, stride=int(args.stride))
    saved = export_ply(pc, out_path, binary=not args.ascii)
    print(f"Exported {pc.points_xyz_mm.shape[0]} points ({precision.value}, stride={args.stride}) -> {saved}")

    if preview_path is not None:
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        iso = render_pointcloud_isometric(pc, width=800, height=600)
        cv2.imwrite(str(preview_path), iso)
        print(f"Saved isometric preview -> {preview_path}")
    return 0


def _cmd_audio_doa(args: argparse.Namespace) -> int:
    from orbbec_pro.audio_array import capture_audio_chunk, estimate_sound_doa, set_mic_gain_db

    set_mic_gain_db(float(args.gain_db))
    chunk = capture_audio_chunk(float(args.duration))
    doa = estimate_sound_doa(chunk)

    if args.save_wav:
        _save_stereo_wav(Path(args.save_wav), chunk.samples_i16, chunk.sample_rate)

    if args.json:
        payload = _to_jsonable(doa)
        payload["duration_s"] = float(args.duration)
        payload["gain_db"] = float(args.gain_db)
        payload["saved_wav"] = args.save_wav
        print(json.dumps(payload, indent=2))
    else:
        print(f"=== Dual-Mic Acoustic DOA ({args.duration:.2f}s @ {args.gain_db:.1f} dB) ===")
        print(_render_ascii_doa(doa))
        if args.save_wav:
            print(f"  Saved WAV: {args.save_wav}")
    return 0


def _cmd_face_liveness(args: argparse.Namespace) -> int:
    import cv2
    from orbbec_pro.hal import AstraProCamera
    from orbbec_pro.perception_3d import FaceLivenessEngine3D

    engine = FaceLivenessEngine3D()
    try:
        verdict = None
        bundle = None
        with AstraProCamera(precision=DepthPrecision.UM_100, enable_depth=True, enable_rgb=True) as cam:
            extrinsics = getattr(cam, "extrinsics", None)
            for _ in range(max(1, int(args.frames))):
                bundle = cam.read_synced()
                verdict = engine.evaluate(bundle, extrinsics=extrinsics)

        assert bundle is not None and verdict is not None
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        annotated = engine.annotate(bundle, verdict)
        cv2.imwrite(str(out_path), annotated)
    finally:
        engine.close()

    if args.json:
        payload = _to_jsonable(verdict)
        payload["output_image"] = str(out_path)
        print(json.dumps(payload, indent=2))
    else:
        status = "LIVE 3D FACE" if verdict.is_live_3d_face else "REJECTED / NOT LIVE"
        print(f"=== 3D Face Liveness: {status} (conf={verdict.confidence:.2f}) ===")
        print(f"  Face Detected      : {verdict.face_detected}")
        print(f"  Nose Depth (mm)    : {verdict.nose_tip_depth_mm}")
        print(f"  Nose-Cheek Relief  : {verdict.nose_to_cheek_relief_mm} mm")
        print(f"  Plane Fit RMS (mm) : {verdict.plane_fit_rms_residual_mm}")
        print(f"  Valid Coverage     : {verdict.valid_depth_coverage * 100:.1f}%")
        print(f"  IR Skin Reflect OK : {verdict.ir_skin_reflectance_ok}")
        if verdict.reject_reasons:
            print(f"  Reject Reasons     : {', '.join(verdict.reject_reasons)}")
        print(f"  Annotated Image    : {out_path}")
    return 0


def _cmd_body_3d(args: argparse.Namespace) -> int:
    import cv2
    from orbbec_pro.hal import AstraProCamera
    from orbbec_pro.perception_3d import BodyGestureTracker3D

    tracker = BodyGestureTracker3D()
    try:
        pose = None
        bundle = None
        with AstraProCamera(precision=DepthPrecision.MM_1, enable_depth=True, enable_rgb=True) as cam:
            extrinsics = getattr(cam, "extrinsics", None)
            for _ in range(max(1, int(args.frames))):
                bundle = cam.read_synced()
                pose = tracker.process(bundle, extrinsics=extrinsics)

        assert bundle is not None and pose is not None
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        annotated = tracker.annotate(bundle, pose)
        cv2.imwrite(str(out_path), annotated)
    finally:
        tracker.close()

    if args.json:
        payload = _to_jsonable(pose)
        payload["output_image"] = str(out_path)
        print(json.dumps(payload, indent=2))
    else:
        print("=== 3D Body Skeleton & Gesture Tracker ===")
        print(f"  Torso Distance (mm): {pose.torso_distance_mm}")
        print(f"  Active Gestures    : {', '.join(pose.active_gestures) if pose.active_gestures else 'none'}")
        if pose.joint_angles_deg:
            print("  Joint Angles (deg) :")
            for k, v in pose.joint_angles_deg.items():
                print(f"    - {k:<22s}: {v:6.1f} deg")
        if pose.joints:
            print(f"  {'Joint':<20s} {'X(mm)':>8s} {'Y(mm)':>8s} {'Z(mm)':>8s} {'Vis':>5s} {'Valid':>5s}")
            print("  " + "-" * 58)
            for name, j in pose.joints.items():
                print(
                    f"  {name:<20s} {j.x_mm:8.1f} {j.y_mm:8.1f} {j.z_mm:8.1f} "
                    f"{j.visibility:5.2f} {'yes' if j.depth_valid else 'no':>5s}"
                )
        print(f"  Annotated Image    : {out_path}")
    return 0


def _cmd_studio(args: argparse.Namespace) -> int:
    import uvicorn
    from orbbec_pro.web_studio import create_studio_app

    app = create_studio_app()
    print(f"Starting Orbbec Astra Pro 3D Web Studio at http://{args.host}:{args.port}")
    uvicorn.run(
        app,
        host=args.host,
        port=int(args.port),
        ws_per_message_deflate=False,
    )
    return 0


def _cmd_benchmark_limits(args: argparse.Namespace) -> int:
    from orbbec_pro.benchmark_limits import (
        DEFAULT_REPORT_PATH,
        load_cached_limits_report,
        run_hardware_benchmark,
    )

    if args.run_live:
        print(f"Running live Silicon Limits hardware torture suite ({args.frames} frames/mode)...")
        report = run_hardware_benchmark(
            save_path=DEFAULT_REPORT_PATH,
            frames_per_mode=int(args.frames),
        )
    else:
        report = load_cached_limits_report()
        if report is None:
            print(
                f"Cached report not found at {DEFAULT_REPORT_PATH}. "
                "Re-run with --run-live to execute the live hardware torture suite.",
                file=sys.stderr,
            )
            return 1

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    sr = report.get("silicon_registers") or {}
    ident = sr.get("identity") or {}
    tri = sr.get("triangulation_model") or {}
    s2d_100 = sr.get("s2d_table_100um") or {}
    s2d_1mm = sr.get("s2d_table_1mm") or {}
    usb = report.get("usb_bus_matrix") or {}
    curve = report.get("depth_precision_curve") or {}
    verdict = report.get("embodied_ai_verdict") or {}

    print("=== Orbbec Astra Pro Silicon Limits Dossier ===")
    print(
        f"Device        : {ident.get('vendor', 'Orbbec')} {ident.get('name', 'Astra Pro')} "
        f"| SN={ident.get('serial_number')} | FW={ident.get('firmware_version')} "
        f"| Generated={report.get('generated_at_utc')}"
    )
    print(
        f"Triangulation : LDDIS={tri.get('baseline_ld_to_ir_mm')} mm | "
        f"DCRCDIS={tri.get('baseline_ir_to_rgb_mm')} mm | ZPD={tri.get('zpd_mm')} mm | "
        f"ZPPS={tri.get('zpps_mm')} mm/px | f_vga={tri.get('focal_length_px_mode')} px | "
        f"PARAM_COEFF={tri.get('param_coeff')}"
    )
    print(
        f"S2D LUT Walls : 100um=[{s2d_100.get('min_nonzero_depth_mm')}, {s2d_100.get('max_table_depth_mm')}] mm | "
        f"1mm=[{s2d_1mm.get('min_nonzero_depth_mm')}, {s2d_1mm.get('max_table_depth_mm')}] mm"
    )

    modes = usb.get("modes") or {}
    if modes:
        print("\n[USB 2.0 480 Mbps Saturation Matrix]")
        print(f"  {'Mode':<36s} {'Depth FPS':>9s} {'IR FPS':>8s} {'RGB FPS':>8s} {'Packed%':>8s} {'Sat':>5s}")
        print("  " + "-" * 78)
        for mname, mdata in modes.items():
            streams = mdata.get("streams") or {}
            dfps = (streams.get("depth") or {}).get("actual_fps")
            ifps = (streams.get("ir") or {}).get("actual_fps")
            rfps = (streams.get("rgb") or {}).get("actual_fps")
            pct = mdata.get("usb2_packed_ceiling_pct", mdata.get("usb2_ceiling_pct"))
            sat = "YES" if mdata.get("saturated") else "no"
            print(
                f"  {mname:<36s} "
                f"{(f'{dfps:.2f}' if dfps is not None else '--'):>9s} "
                f"{(f'{ifps:.2f}' if ifps is not None else '--'):>8s} "
                f"{(f'{rfps:.2f}' if rfps is not None else '--'):>8s} "
                f"{(f'{pct:.1f}%' if pct is not None else '--'):>8s} "
                f"{sat:>5s}"
            )

    buckets = curve.get("buckets") or []
    if buckets:
        print("\n[Empirical Depth Precision: Single-Frame vs 16-Frame Super-Fusion]")
        print(f"  {'Bucket (mm)':<14s} {'Mean Z':>8s} {'1F sigma':>9s} {'16F sigma':>10s} {'Gain':>7s} {'Q-Step':>8s}")
        print("  " + "-" * 60)
        for b in buckets:
            if not b.get("populated"):
                continue
            mz = b.get("mean_depth_mm")
            s1 = b.get("single_frame_sigma_mm")
            s16 = b.get("fused_16frame_sigma_mm")
            gn = b.get("noise_reduction_factor")
            qs = b.get("quantization_step_100um_mm")
            print(
                f"  {str(b.get('label', '')):<14s} "
                f"{(f'{mz:.1f}' if mz is not None else '--'):>8s} "
                f"{(f'{s1:.3f}' if s1 is not None else '--'):>9s} "
                f"{(f'{s16:.3f}' if s16 is not None else '--'):>10s} "
                f"{(f'{gn:.2f}x' if gn is not None else '--'):>7s} "
                f"{(f'{qs:.2f}' if qs is not None else '--'):>8s}"
            )
    roi = curve.get("global_best_planar_roi_30x30") or {}
    if roi:
        print(
            f"  30x30 Planar ROI Floor: sigma={roi.get('roi_30x30_mean_sigma_mm')} mm "
            f"@ Z={roi.get('roi_mean_depth_mm')} mm (plane RMS={roi.get('roi_plane_fit_rms_mm')} mm)"
        )

    if verdict:
        print("\n[Embodied AI Hardware Verdicts]")
        for k in (
            "manipulation_0_45_to_1_2m",
            "indoor_mobile_slam_0_5_to_4_5m",
            "sub_mm_micro_motion_roi",
            "dark_night_vision_0_lux",
        ):
            v = verdict.get(k)
            if isinstance(v, dict):
                print(f"  - {k:<32s}: {v.get('status')}")
    return 0


def _cmd_grasp_6dof(args: argparse.Namespace) -> int:
    import cv2
    from orbbec_pro.embodied_robotics import TabletopGraspPlanner3D
    from orbbec_pro.hal import AstraProCamera

    planner = TabletopGraspPlanner3D(max_gripper_mm=float(args.max_gripper_mm))
    with AstraProCamera(precision=DepthPrecision.UM_100, enable_depth=True, enable_rgb=True) as cam:
        bundle = None
        for _ in range(5):
            bundle = cam.read_synced()
        assert bundle is not None
        extrinsics = getattr(cam, "extrinsics", None)

    result = planner.analyze(bundle, extrinsics=extrinsics)
    hud = planner.render_grasp_hud(bundle, result)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), hud)

    if args.json:
        payload = _to_jsonable(result)
        payload["output_image"] = str(out_path)
        print(json.dumps(payload, indent=2))
    else:
        print(f"=== 6-DoF Tabletop Grasp Planner (max_gripper={args.max_gripper_mm:.1f} mm) ===")
        if result.plane is not None:
            p = result.plane
            print(
                f"  Support Plane : Z={p.plane_distance_mm:.1f} mm | "
                f"Tilt={p.camera_tilt_deg:.1f} deg | RMS={p.inlier_rms_mm:.2f} mm | "
                f"Inliers={p.inlier_count} ({p.inlier_ratio * 100:.1f}%)"
            )
        else:
            print("  Support Plane : NOT DETECTED")
        print(f"  Objects Found : {len(result.objects)} | Best Grasp: {result.best_grasp_id} | {result.processing_ms:.1f} ms")
        if result.objects:
            print(
                f"  {'ID':>3s} {'L x W x H (mm)':<18s} {'Vol(cm3)':>8s} "
                f"{'Grasp XYZ (mm)':<24s} {'Jaw(mm)':>8s} {'Clr':>4s} {'OK':>4s}"
            )
            print("  " + "-" * 74)
            for o in result.objects:
                l_mm, w_mm, h_mm = o.dimensions_lwh_mm
                gx, gy, gz = o.grasp_center_xyz_mm
                print(
                    f"  {o.object_id:3d} {f'{l_mm:.0f}x{w_mm:.0f}x{h_mm:.0f}':<18s} {o.volume_cm3:8.1f} "
                    f"{f'({gx:+.0f},{gy:+.0f},{gz:.0f})':<24s} {o.jaw_opening_mm:8.1f} "
                    f"{'yes' if o.clearance_ok else 'no':>4s} {'YES' if o.graspable else 'no':>4s}"
                )
        print(f"  Saved HUD PNG : {out_path}")
    return 0


def _cmd_nav_bev(args: argparse.Namespace) -> int:
    import cv2
    from orbbec_pro.embodied_robotics import (
        MobileNavigationEngine3D,
        TabletopGraspPlanner3D,
        build_vla_scene_graph,
    )
    from orbbec_pro.hal import AstraProCamera

    with AstraProCamera(precision=DepthPrecision.UM_100, enable_depth=True, enable_rgb=True) as cam:
        bundle = None
        for _ in range(5):
            bundle = cam.read_synced()
        assert bundle is not None
        telemetry = cam.get_telemetry()
        extrinsics = getattr(cam, "extrinsics", None)

    doa = None
    audio_err = None
    if args.with_audio:
        try:
            from orbbec_pro.audio_array import capture_audio_chunk, estimate_sound_doa

            chunk = capture_audio_chunk(0.6)
            doa = estimate_sound_doa(chunk)
        except Exception as exc:
            audio_err = str(exc)

    grasp_res = TabletopGraspPlanner3D().analyze(bundle, extrinsics=extrinsics)
    nav_engine = MobileNavigationEngine3D()
    nav_res = nav_engine.analyze(bundle, doa=doa, grasp_objects=grasp_res.objects)
    bev_img = nav_engine.render_bev_hud(nav_res)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), bev_img)

    vla_graph = build_vla_scene_graph(telemetry, grasp_res, nav_res)
    if args.vla_json:
        vla_path = Path(args.vla_json)
        vla_path.parent.mkdir(parents=True, exist_ok=True)
        vla_path.write_text(json.dumps(vla_graph, indent=2), encoding="utf-8")

    print("=== 2.5D Bird's-Eye Navigation & Virtual 120-Ray LiDAR ===")
    print(f"  Safety Status : {nav_res.safety_status}")
    print(f"  Best Heading  : {nav_res.best_heading_deg:+.1f} deg (corridor={nav_res.max_clear_corridor_mm:.0f} mm)")
    print(
        f"  Min Obstacle  : "
        f"{f'{nav_res.min_obstacle_distance_mm:.0f} mm' if nav_res.min_obstacle_distance_mm is not None else 'NONE'}"
    )
    print(f"  Free Area     : {nav_res.free_area_m2:.2f} m^2 | Latency: {nav_res.processing_ms:.1f} ms")
    if nav_res.audio_target is not None:
        at = nav_res.audio_target
        print(
            f"  3D Sound Lock : az={at.azimuth_deg:+.1f} deg (conf={at.confidence:.2f}) "
            f"xyz={at.matched_xyz_mm} obj={at.matched_object_id}"
        )
    elif audio_err:
        print(f"  Audio DOA     : skipped ({audio_err})")
    print(f"  Saved BEV PNG : {out_path}")
    if args.vla_json:
        print(f"  Saved VLA JSON: {args.vla_json}")
    return 0


def _cmd_reconstruct_mesh(args: argparse.Namespace) -> int:
    import cv2
    from orbbec_pro.advanced_optics import MultiFrameMeshReconstructor3D
    from orbbec_pro.hal import AstraProCamera

    n_frames = max(1, int(args.frames))
    stride = max(1, int(args.stride))
    reconstructor = MultiFrameMeshReconstructor3D()

    with AstraProCamera(precision=DepthPrecision.UM_100, enable_depth=True, enable_rgb=True) as cam:
        extrinsics = getattr(cam, "extrinsics", None)
        for _ in range(3):
            cam.read_synced()
        for _ in range(n_frames):
            bundle = cam.read_synced()
            reconstructor.push_frame(bundle.depth, rgb=bundle.rgb, extrinsics=extrinsics)

    res = reconstructor.finalize(mesh_stride=stride)
    obj_path, n_verts, n_tris = reconstructor.export_obj(Path(args.out_obj), mesh_stride=stride)

    normals_path = Path(args.out_normals)
    normals_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(normals_path), res.normal_map_bgr)

    print("=== Multi-Frame Variance-Weighted 3D Mesh Reconstructor ===")
    print(f"  Frames Fused  : {res.frames_integrated} (mesh stride={stride})")
    print(f"  Mesh Geometry : {n_verts} vertices | {n_tris} triangles")
    print(f"  Median SigmaZ : {res.median_sigma_mm:.4f} mm | Valid Ratio: {res.valid_ratio * 100:.1f}%")
    print(f"  Saved .OBJ    : {obj_path}")
    print(f"  Saved Normals : {normals_path}")
    return 0


def _cmd_vibrometer(args: argparse.Namespace) -> int:
    import cv2
    from orbbec_pro.advanced_optics import OpticalMicroMotionVibrometer
    from orbbec_pro.hal import AstraProCamera

    n_frames = max(4, int(args.frames))
    depth_frames = []
    with AstraProCamera(precision=DepthPrecision.UM_100, enable_depth=True, enable_rgb=False) as cam:
        for _ in range(5):
            cam.read_synced()
        for _ in range(n_frames):
            depth_frames.append(cam.read_synced().depth)

    vib = OpticalMicroMotionVibrometer()
    res = vib.analyze_sequence(depth_frames)
    hud = vib.render_vibrometer_hud(res, ref_depth=depth_frames[0])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), hud)

    if args.json:
        payload = _to_jsonable(res)
        payload["output_image"] = str(out_path)
        print(json.dumps(payload, indent=2))
    else:
        print("=== Optical Micro-Motion & Respiration Vibrometer (100um) ===")
        print(f"  Motion Regime : {res.motion_regime}")
        print(f"  Peak-to-Peak  : {res.peak_to_peak_mm:.4f} mm | RMS: {res.rms_amplitude_mm:.4f} mm")
        print(f"  Dominant Freq : {res.dominant_freq_hz:.3f} Hz ({res.rate_bpm:.1f} BPM) | SNR: {res.spectral_snr_db:.1f} dB")
        print(f"  ROI / Range   : {res.roi_xywh} @ {res.mean_distance_mm:.1f} mm ({res.frame_count} frames, {res.effective_fps:.1f} FPS)")
        print(f"  Saved Plot PNG: {out_path}")
    return 0


def _cmd_spectral_material(args: argparse.Namespace) -> int:
    import cv2
    from orbbec_pro.advanced_optics import CrossSpectralMaterialScanner
    from orbbec_pro.hal import AstraProCamera

    with AstraProCamera(
        precision=DepthPrecision.UM_100,
        enable_depth=True,
        enable_rgb=True,
        enable_ir=True,
        ir_width=640,
        ir_height=480,
    ) as cam:
        bundle = None
        for _ in range(5):
            bundle = cam.read_synced()
        assert bundle is not None
        if bundle.ir is None and hasattr(cam, "read_ir_frame"):
            try:
                bundle = dataclasses.replace(bundle, ir=cam.read_ir_frame())
            except Exception:
                pass
        extrinsics = getattr(cam, "extrinsics", None)

    scanner = CrossSpectralMaterialScanner()
    res = scanner.analyze(bundle, extrinsics=extrinsics)
    hud = scanner.render_material_hud(bundle, res)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), hud)

    if args.json:
        payload = {
            "glass_hazard_detected": bool(res.glass_hazard_detected),
            "glass_hazard_bboxes": [list(b) for b in res.glass_hazard_bboxes],
            "nir_rgb_ratio_mean": round(float(res.nir_rgb_ratio_mean), 4),
            "class_ratios": {k: round(float(v), 5) for k, v in res.class_ratios.items()},
            "output_image": str(out_path),
        }
        print(json.dumps(payload, indent=2))
    else:
        print("=== 850nm Cross-Spectral Material & Glass Hazard Scanner ===")
        if res.glass_hazard_detected:
            print(f"  ALERT         : GLASS / SPECULAR HAZARD DETECTED ({len(res.glass_hazard_bboxes)} region(s))")
            for idx, (bx, by, bw, bh) in enumerate(res.glass_hazard_bboxes, start=1):
                print(f"    - Hazard #{idx}: x={bx}, y={by}, w={bw}, h={bh}")
        else:
            print("  Hazard Status : PATH CLEAR (no invisible glass/specular dropouts)")
        print(f"  Mean NIR/RGB  : {res.nir_rgb_ratio_mean:.3f}")
        print("  Class Breakdown:")
        for cname, frac in res.class_ratios.items():
            print(f"    - {cname:<30s}: {frac * 100:5.2f}%")
        print(f"  Saved HUD PNG : {out_path}")
    return 0


def _cmd_deep_water_limits(args: argparse.Namespace) -> int:
    from orbbec_pro.deep_water_torture import (
        DEFAULT_DEEP_WATER_REPORT_PATH,
        load_cached_deep_water_report,
        run_deep_water_torture,
    )

    if args.run_live:
        print("Running live Deep-Water Bare-Metal Torture Suite across 6 hardware frontiers...")
        report = run_deep_water_torture(save_path=DEFAULT_DEEP_WATER_REPORT_PATH)
    else:
        report = load_cached_deep_water_report()
        if report is None:
            print(
                f"Cached deep-water report not found at {DEFAULT_DEEP_WATER_REPORT_PATH}. "
                "Re-run with --run-live to execute the bare-metal torture suite.",
                file=sys.stderr,
            )
            return 1

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    e1 = report.get("exp1_sonix_xu_and_dim_fps") or {}
    xu = e1.get("sonix_xu_readonly_audit") or {}
    xu_sels = [k for k, v in (xu.get("selectors") or {}).items() if isinstance(v, dict) and v.get("present")]
    e2 = report.get("exp2_laser_pipeline_latency_tdm") or {}
    e2_sum = e2.get("summary") or {}
    tdm = e2.get("two_camera_tdm_strobe_ceiling") or {}
    e3 = report.get("exp3_hole_software_filter_torture") or {}
    sf_cmp = (e3.get("software_filter") or {}).get("comparison_orig_vs_sf0") or {}
    hf = e3.get("hole_filter") or {}
    hf1_f = (hf.get("hole_filter_1_on") or {}).get("temporal_boundary_flicker_pixels")
    hf0_f = (hf.get("hole_filter_0_off") or {}).get("temporal_boundary_flicker_pixels")
    e4 = report.get("exp4_hdr_ir_gain_exposure_sweep") or {}
    hdr3 = e4.get("optimal_3bracket_hdr") or {}
    e5 = report.get("exp5_planar_radial_warp_and_grazing") or {}
    warp = e5.get("planar_radial_warp") or {}
    graz = e5.get("grazing_incidence_curve") or {}
    e6 = report.get("exp6_alsa_crosstalk_xhci_overrun") or {}
    e6_load = (e6.get("usb_max_load_37mbps") or {}).get("concurrent_video_load") or {}
    e6_delta = e6.get("delta_load_vs_idle") or {}

    print("=== Orbbec Astra Pro Deep-Water Bare-Metal Torture Limits ===")
    print(
        f"Schema / Time  : v{report.get('schema_version')} | "
        f"Generated={report.get('generated_at_utc')} | Duration={report.get('total_duration_s')}s"
    )
    print(
        f"1. Sonix XU    : UnitID={xu.get('unit_id')} {xu.get('guid')} | "
        f"Active Selectors={xu_sels} | Writes={xu.get('write_queries_issued', 0)}"
    )
    print(
        f"2. Laser / TDM : Recovery={e2_sum.get('command_to_speckle_recovery_mean_ms')} ms "
        f"({e2_sum.get('buffered_frames_before_effect_mean')} buffered frames) | "
        f"2-Cam Strict TDM={tdm.get('strict_zero_overlap_per_camera_hz')} Hz/cam"
    )
    print(
        f"3. Filters     : SOFTWARE_FILTER=2 flying-px reduction={sf_cmp.get('edge_flying_pixel_reduction_pct')}% | "
        f"HOLE_FILTER flicker {hf1_f} -> {hf0_f} px"
    )
    print(
        f"4. 7-Bit & HDR : IR_GAIN>128 blackout cliff={e4.get('gain_192_cmos_blackout_cliff_detected')} | "
        f"3-Bracket HDR +{hdr3.get('new_pixels_recovered_by_3bracket')} px "
        f"(-{hdr3.get('relative_hole_reduction_pct')}% holes, +{hdr3.get('absolute_coverage_gain_pct_pts')} pp)"
    )
    print(
        f"5. Geometry    : Wall Planarity RMS={warp.get('global_plane_rms_mm')} mm @ "
        f"{warp.get('plane_mean_depth_mm')} mm (radial warp={warp.get('center_to_edge_warp_mm')} mm) | "
        f"Max Grazing={graz.get('max_usable_grazing_angle_deg')} deg"
    )
    print(
        f"6. Max-Load Mic: {e6_load.get('estimated_aggregate_usb_mbps')} MB/s | "
        f"Zero Dropouts={e6_delta.get('zero_dropouts_under_load')} | Verdict={e6_delta.get('verdict')}"
    )
    return 0


def _cmd_hdr_depth(args: argparse.Namespace) -> int:
    import cv2
    from orbbec_pro.embodied_advanced_apps import HDRDepthFusionEngine
    from orbbec_pro.hal import AstraProCamera

    engine = HDRDepthFusionEngine()
    with AstraProCamera(precision=DepthPrecision.UM_100, enable_depth=True, enable_rgb=False, enable_ir=True) as cam:
        nominal_bundle = None
        for _ in range(3):
            nominal_bundle = cam.read_synced()
        assert nominal_bundle is not None
        hdr_res, _synthesized = engine.capture_live_hdr_burst(cam)

    nominal_depth = getattr(hdr_res, "nominal_depth_frame", None)
    if nominal_depth is None:
        nominal_depth = nominal_bundle.depth
    hud = engine.render_hdr_hud(nominal_depth, hdr_res)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), hud)

    if args.json:
        payload = {
            "brackets_fused": int(hdr_res.brackets_fused),
            "single_nominal_valid_ratio": round(float(hdr_res.single_nominal_valid_ratio), 5),
            "hdr_fused_valid_ratio": round(float(hdr_res.hdr_fused_valid_ratio), 5),
            "coverage_gain_pct": round(float(hdr_res.coverage_gain_pct), 3),
            "flying_pixels_purged": int(hdr_res.flying_pixels_purged),
            "recovered_dark_or_far_pixels": int(hdr_res.recovered_dark_or_far_pixels),
            "recovered_bright_close_pixels": int(hdr_res.recovered_bright_close_pixels),
            "processing_ms": round(float(hdr_res.processing_ms), 2),
            "output_image": str(out_path),
        }
        print(json.dumps(payload, indent=2))
    else:
        print("=== 3-Bracket Structured-Light HDR Depth & Flying-Pixel Purifier ===")
        print(
            f"  Valid Coverage : Nominal {hdr_res.single_nominal_valid_ratio * 100:.1f}% -> "
            f"HDR {hdr_res.hdr_fused_valid_ratio * 100:.1f}% ({hdr_res.coverage_gain_pct:+.2f} pp)"
        )
        print(f"  Flying Purged  : {hdr_res.flying_pixels_purged:,} px")
        print(
            f"  Recovered Px   : Dark/Far +{hdr_res.recovered_dark_or_far_pixels:,} | "
            f"Bright/Close +{hdr_res.recovered_bright_close_pixels:,}"
        )
        print(f"  Latency / Out  : {hdr_res.processing_ms:.1f} ms | {out_path}")
    return 0


def _cmd_safety_fence(args: argparse.Namespace) -> int:
    import cv2
    from orbbec_pro.embodied_advanced_apps import VolumetricSafetyFence3D
    from orbbec_pro.hal import AstraProCamera

    n_frames = max(2, int(args.frames))
    depth_frames = []
    last_bundle = None
    with AstraProCamera(precision=DepthPrecision.UM_100, enable_depth=True, enable_rgb=True) as cam:
        for _ in range(3):
            cam.read_synced()
        for _ in range(n_frames):
            last_bundle = cam.read_synced()
            depth_frames.append(last_bundle.depth)
    assert last_bundle is not None

    fence = VolumetricSafetyFence3D(
        estop_distance_mm=float(args.estop_mm),
        warning_distance_mm=float(args.warn_mm),
    )
    status = fence.evaluate_sequence(depth_frames)
    hud = fence.render_safety_hud(last_bundle, status)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), hud)

    if args.json:
        payload = _to_jsonable(status)
        payload["frames_evaluated"] = n_frames
        payload["estop_distance_mm"] = float(args.estop_mm)
        payload["warning_distance_mm"] = float(args.warn_mm)
        payload["output_image"] = str(out_path)
        print(json.dumps(payload, indent=2))
    else:
        ttc_str = f"{status.ttc_sec:.2f} s" if status.ttc_sec is not None else "N/A"
        near_str = f"{status.nearest_intruder_mm:.1f} mm" if status.nearest_intruder_mm is not None else "NONE"
        print(
            f"=== ISO/TS 15066 3D Safety Light-Curtain "
            f"(E-STOP<={args.estop_mm:.0f}mm, WARN<={args.warn_mm:.0f}mm) ==="
        )
        print(f"  Zone State     : {status.zone_state}")
        print(f"  Speed Override : {status.speed_override_scale * 100:.1f}%")
        print(f"  Nearest Object : {near_str} ({status.intruder_point_count} pts)")
        print(f"  Closing Speed  : {status.closing_speed_mm_s:.1f} mm/s | TTC: {ttc_str}")
        if status.velocity_xyz_mm_s is not None:
            vx, vy, vz = status.velocity_xyz_mm_s
            print(f"  Velocity XYZ   : ({vx:+.1f}, {vy:+.1f}, {vz:+.1f}) mm/s")
        print(f"  Saved HUD PNG  : {out_path}")
    return 0


def _cmd_metrology_qa(args: argparse.Namespace) -> int:
    import cv2
    from orbbec_pro.embodied_advanced_apps import VolumetricMetrologyInspector3D
    from orbbec_pro.hal import AstraProCamera

    with AstraProCamera(precision=DepthPrecision.UM_100, enable_depth=True, enable_rgb=True) as cam:
        bundle = None
        for _ in range(5):
            bundle = cam.read_synced()
        assert bundle is not None
        extrinsics = getattr(cam, "extrinsics", None)

    inspector = VolumetricMetrologyInspector3D()
    res = inspector.inspect(bundle, defect_thresh_mm=float(args.defect_mm))
    hud = inspector.render_metrology_hud(bundle, res, extrinsics=extrinsics)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), hud)

    if args.json:
        payload = _to_jsonable(res)
        payload["defect_thresh_mm"] = float(args.defect_mm)
        payload["output_image"] = str(out_path)
        print(json.dumps(payload, indent=2))
    else:
        print(f"=== 3D Riemann Volume Cubing & Surface Flatness QA (defect>={args.defect_mm:.1f}mm) ===")
        if res.planarity is not None:
            p = res.planarity
            print(
                f"  Surface Grade  : {p.qa_grade} (ISO={'PASS' if p.iso_pass else 'FAIL'}) | "
                f"RMS={p.flatness_rms_mm:.2f} mm | P-V={p.peak_to_valley_mm:.2f} mm"
            )
            print(
                f"  Bulge / Dent   : max +{p.max_bulge_mm:.2f} / -{p.max_dent_mm:.2f} mm | "
                f"Defects: {p.bulge_defect_count} bulge, {p.dent_defect_count} dent"
            )
        else:
            print("  Surface Grade  : NO REFERENCE PLANE DETECTED")
        print(f"  Total Volume   : {res.total_integrated_volume_cm3:.1f} cm^3 ({len(res.items)} item(s))")
        if res.items:
            print(f"  {'ID':>3s} {'OBB LxWxH (mm)':<18s} {'True Vol(cm3)':>14s} {'Fill%':>7s} {'DimWt(kg)':>10s}")
            print("  " + "-" * 58)
            for item in res.items:
                l_mm, w_mm, h_mm = item.obb_lwh_mm
                print(
                    f"  {item.item_id:3d} {f'{l_mm:.0f}x{w_mm:.0f}x{h_mm:.0f}':<18s} "
                    f"{item.integrated_volume_cm3:14.1f} {item.fill_factor * 100:6.1f}% "
                    f"{item.shipping_dim_weight_kg:10.3f}"
                )
        print(f"  Saved HUD PNG  : {out_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="orbbec-pro",
        description="Orbbec Astra Pro 3D Structured-Light HAL, Perception & WebGL Studio CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Diagnose OS, OpenNI2, USB, RGB, audio & device telemetry")
    p_doc.add_argument("--json", action="store_true", help="Output diagnostic report as JSON")
    p_doc.add_argument("--no-open", action="store_true", help="Do not open physical camera device")
    p_doc.set_defaults(func=_cmd_doctor)

    p_cap = sub.add_parser("capture-all", help="Capture RGB-D, point cloud, dashboard & audio DOA")
    p_cap.add_argument("--out-dir", default="output", help="Output directory (default: output)")
    p_cap.add_argument("--precision", choices=("100um", "1mm"), default="100um", help="Depth precision mode")
    p_cap.add_argument("--warmup", type=int, default=8, help="Warmup frames before saving")
    p_cap.set_defaults(func=_cmd_capture_all)

    p_ir = sub.add_parser("laser-ir-compare", help="Compare active 850nm laser speckle vs passive NIR")
    p_ir.add_argument("--out-dir", default="output", help="Output directory (default: output)")
    p_ir.set_defaults(func=_cmd_laser_ir_compare)

    p_pc = sub.add_parser("pointcloud", help="Capture RGB-D and export PLY point cloud + preview")
    p_pc.add_argument("--out", default="output/scene.ply", help="Output PLY path")
    p_pc.add_argument("--preview", default="output/scene_3d.png", help="Output isometric PNG preview path")
    p_pc.add_argument("--precision", choices=("100um", "1mm"), default="100um", help="Depth precision mode")
    p_pc.add_argument("--ascii", action="store_true", help="Export ASCII PLY instead of binary")
    p_pc.add_argument("--stride", type=int, default=1, help="Pixel subsampling stride")
    p_pc.set_defaults(func=_cmd_pointcloud)

    p_doa = sub.add_parser("audio-doa", help="Measure dual-mic acoustic DOA via GCC-PHAT")
    p_doa.add_argument("--duration", type=float, default=2.0, help="Capture duration in seconds")
    p_doa.add_argument("--gain-db", type=float, default=24.0, help="Mic capture gain in dB (0..60)")
    p_doa.add_argument("--save-wav", default=None, help="Optional path to save stereo 16kHz WAV")
    p_doa.add_argument("--json", action="store_true", help="Output DOA result as JSON")
    p_doa.set_defaults(func=_cmd_audio_doa)

    p_fl = sub.add_parser("face-liveness", help="Run 3D structured-light face anti-spoofing")
    p_fl.add_argument("--frames", type=int, default=3, help="Number of frames to process")
    p_fl.add_argument("--out", default="output/face_liveness.png", help="Annotated output PNG path")
    p_fl.add_argument("--json", action="store_true", help="Output verdict as JSON")
    p_fl.set_defaults(func=_cmd_face_liveness)

    p_b3 = sub.add_parser("body-3d", help="Run 3D body skeleton & gesture tracking")
    p_b3.add_argument("--frames", type=int, default=3, help="Number of frames to process")
    p_b3.add_argument("--out", default="output/body_3d.png", help="Annotated output PNG path")
    p_b3.add_argument("--json", action="store_true", help="Output 3D pose as JSON")
    p_b3.set_defaults(func=_cmd_body_3d)

    p_st = sub.add_parser("studio", help="Launch real-time FastAPI + Three.js WebGL 3D Studio")
    p_st.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    p_st.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    p_st.set_defaults(func=_cmd_studio)

    p_bl = sub.add_parser("benchmark-limits", help="Inspect cached Silicon Limits dossier or run live hardware torture suite")
    bl_mode = p_bl.add_mutually_exclusive_group()
    bl_mode.add_argument("--cached", action="store_true", help="Load cached hardware_limits_report.json (default)")
    bl_mode.add_argument("--run-live", action="store_true", help="Re-run the full live USB hardware torture benchmark")
    p_bl.add_argument("--frames", type=int, default=40, help="Frames per USB mode when running live (default: 40)")
    p_bl.add_argument("--json", action="store_true", help="Output full benchmark report as JSON")
    p_bl.set_defaults(func=_cmd_benchmark_limits)

    p_gr = sub.add_parser("grasp-6dof", help="Segment tabletop objects and synthesize 6-DoF parallel-jaw grasps")
    p_gr.add_argument("--max-gripper-mm", type=float, default=95.0, help="Max parallel-jaw opening in mm (default: 95.0)")
    p_gr.add_argument("--out", default="output/grasp_6dof.png", help="Output annotated HUD PNG path")
    p_gr.add_argument("--json", action="store_true", help="Output grasp result as JSON")
    p_gr.set_defaults(func=_cmd_grasp_6dof)

    p_nv = sub.add_parser("nav-bev", help="Generate 2.5D BEV occupancy map, 120-ray virtual LiDAR & VLA scene graph")
    p_nv.add_argument("--with-audio", action="store_true", help="Capture 0.6s dual-mic audio DOA for 3D acoustic grounding")
    p_nv.add_argument("--out", default="output/nav_bev.png", help="Output BEV radar PNG path")
    p_nv.add_argument("--vla-json", default="output/vla_scene.json", help="Optional path to export VLA scene graph JSON")
    p_nv.set_defaults(func=_cmd_nav_bev)

    p_rm = sub.add_parser("reconstruct-mesh", help="Fuse multi-frame 100um depth into a clean .OBJ mesh + photometric normals")
    p_rm.add_argument("--frames", type=int, default=16, help="Number of 100um depth frames to fuse (default: 16)")
    p_rm.add_argument("--stride", type=int, default=2, help="Mesh grid subsampling stride (default: 2)")
    p_rm.add_argument("--out-obj", default="output/fused_mesh.obj", help="Output Wavefront .OBJ mesh path")
    p_rm.add_argument("--out-normals", default="output/normals.png", help="Output photometric normal map PNG path")
    p_rm.set_defaults(func=_cmd_reconstruct_mesh)

    p_vb = sub.add_parser("vibrometer", help="Run non-contact sub-millimeter micro-motion & respiration vibrometer")
    p_vb.add_argument("--frames", type=int, default=75, help="Number of 100um frames to analyze (~2.5s @ 30fps)")
    p_vb.add_argument("--out", default="output/vibrometer.png", help="Output oscilloscope HUD PNG path")
    p_vb.add_argument("--json", action="store_true", help="Output vibrometry metrics as JSON")
    p_vb.set_defaults(func=_cmd_vibrometer)

    p_sm = sub.add_parser("spectral-material", help="Run 850nm cross-spectral material & invisible-glass hazard scanner")
    p_sm.add_argument("--out", default="output/spectral_material.png", help="Output material overlay PNG path")
    p_sm.add_argument("--json", action="store_true", help="Output spectral material analysis as JSON")
    p_sm.set_defaults(func=_cmd_spectral_material)

    p_dw = sub.add_parser("deep-water-limits", help="Inspect cached Deep-Water bare-metal torture limits or run live sweep")
    dw_mode = p_dw.add_mutually_exclusive_group()
    dw_mode.add_argument("--cached", action="store_true", help="Load cached deep_water_limits_report.json (default)")
    dw_mode.add_argument("--run-live", action="store_true", help="Execute live 6-frontier deep-water torture suite")
    p_dw.add_argument("--json", action="store_true", help="Output full deep-water limits report as JSON")
    p_dw.set_defaults(func=_cmd_deep_water_limits)

    p_hdr = sub.add_parser("hdr-depth", help="Capture 3-bracket HDR structured-light depth & purge silhouette flying pixels")
    p_hdr.add_argument("--out", default="output/hdr_depth.png", help="Output HDR comparison HUD PNG path")
    p_hdr.add_argument("--json", action="store_true", help="Output HDR depth telemetry as JSON")
    p_hdr.set_defaults(func=_cmd_hdr_depth)

    p_sf = sub.add_parser("safety-fence", help="Run ISO/TS 15066 3D volumetric safety light-curtain & TTC guard")
    p_sf.add_argument("--frames", type=int, default=8, help="Number of rapid depth frames to evaluate (default: 8)")
    p_sf.add_argument("--estop-mm", type=float, default=650.0, help="Critical E-STOP distance in mm (default: 650.0)")
    p_sf.add_argument("--warn-mm", type=float, default=1300.0, help="Warning slowdown distance in mm (default: 1300.0)")
    p_sf.add_argument("--out", default="output/safety_fence.png", help="Output safety HUD PNG path")
    p_sf.add_argument("--json", action="store_true", help="Output safety status as JSON")
    p_sf.set_defaults(func=_cmd_safety_fence)

    p_mq = sub.add_parser("metrology-qa", help="Run 3D Riemann solid volume cubing & sub-mm surface flatness defect QA")
    p_mq.add_argument("--defect-mm", type=float, default=5.0, help="Localized bulge/dent defect threshold in mm (default: 5.0)")
    p_mq.add_argument("--out", default="output/metrology_qa.png", help="Output metrology HUD PNG path")
    p_mq.add_argument("--json", action="store_true", help="Output metrology QA result as JSON")
    p_mq.set_defaults(func=_cmd_metrology_qa)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `orbbec-pro`."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
