"""Unified CLI for Orbbec Astra Pro HAL, calibration, perception, and 3D Web Studio."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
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
        report["usb_devices_note"] = "macOS USB inspection skipped; use 'system_profiler SPUSBDataType'."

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
        elif report["os"] == "Linux":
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
        aligned_rgb = align_rgb_to_depth(bundle.depth, bundle.rgb)
        cv2.imwrite(str(out_dir / "rgbd_aligned.png"), aligned_rgb)

    pc = depth_to_pointcloud(bundle.depth, rgb=bundle.rgb, stride=1)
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

    pc = depth_to_pointcloud(bundle.depth, rgb=bundle.rgb, stride=int(args.stride))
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
            for _ in range(max(1, int(args.frames))):
                bundle = cam.read_synced()
                verdict = engine.evaluate(bundle)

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
            for _ in range(max(1, int(args.frames))):
                bundle = cam.read_synced()
                pose = tracker.process(bundle)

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
    uvicorn.run(app, host=args.host, port=int(args.port))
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
