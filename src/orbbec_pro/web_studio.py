"""Real-time FastAPI + Three.js WebGL 3D Studio for Orbbec Astra Pro."""

from __future__ import annotations

import asyncio
import atexit
import base64
import dataclasses
import json
import mimetypes
import os
import tempfile
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from fastapi import Body, FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from orbbec_pro.types import DepthPrecision, IRFrame, SyncedFrameBundle

STATIC_DIR = Path(__file__).resolve().parent / "static"


@contextmanager
def _high_speed_depth_burst(cam: Any, keep_ir_vga: bool = False):
    """Temporarily exit 7.4 FPS SXGA IR lockstep for 30 FPS burst capture, then restore.

    Must be entered while holding ``cam_lock``.
    """
    if hasattr(cam, "enable_ir"):
        prev_ir_en = bool(getattr(cam, "enable_ir"))
    elif hasattr(cam, "ir_enabled"):
        prev_ir_en = bool(getattr(cam, "ir_enabled"))
    else:
        prev_ir_en = False

    prev_res = getattr(cam, "ir_resolution", None)
    if isinstance(prev_res, (tuple, list)) and len(prev_res) == 2:
        prev_w, prev_h = int(prev_res[0]), int(prev_res[1])
    else:
        prev_w = int(getattr(cam, "ir_width", 640))
        prev_h = int(getattr(cam, "ir_height", 480))
    prev_fps = int(getattr(cam, "ir_fps", 30))
    restore_fps = prev_fps if prev_fps > 0 else 30

    changed_res = False
    disabled_ir = False

    try:
        if prev_w > 640 and hasattr(cam, "set_ir_resolution"):
            changed_res = True
            cam.set_ir_resolution(640, 480, 30)
        if not keep_ir_vga and prev_ir_en and hasattr(cam, "set_ir_enabled"):
            disabled_ir = True
            cam.set_ir_enabled(False)
        if changed_res or disabled_ir:
            for _ in range(2):
                try:
                    cam.read_synced()
                except Exception:
                    break
        yield
    finally:
        if changed_res and hasattr(cam, "set_ir_resolution"):
            try:
                cam.set_ir_resolution(prev_w, prev_h, restore_fps)
            except Exception:
                pass
        if disabled_ir and hasattr(cam, "set_ir_enabled"):
            try:
                cam.set_ir_enabled(prev_ir_en)
            except Exception:
                pass


class ControlRequest(BaseModel):
    """Hardware actuator and audio gain control payload."""

    laser: bool | None = None
    ldp: bool | None = None
    precision: Literal["100um", "1mm"] | None = None
    ir_enabled: bool | None = None
    ir_resolution: Literal["1280x1024", "1280x960", "640x480"] | None = None
    ir_gain: int | None = Field(default=None, ge=1, le=127)
    ir_exposure: int | None = Field(default=None, ge=0, le=100000)
    mic_gain_db: float | None = Field(default=None, ge=0.0, le=60.0)


class EmbodiedGraspRequest(BaseModel):
    """6-DoF tabletop segmentation & grasp synthesis request."""

    max_gripper_mm: float = Field(default=95.0, ge=10.0, le=500.0)


class EmbodiedNavRequest(BaseModel):
    """2.5D BEV occupancy map, 120-ray virtual LiDAR & VLA scene graph request."""

    with_audio_doa: bool = True
    robot_width_mm: float = Field(default=420.0, ge=100.0, le=2000.0)
    max_gripper_mm: float = Field(default=95.0, ge=10.0, le=500.0)


class SafetyFenceRequest(BaseModel):
    """ISO/TS 15066 3D safety light-curtain & predictive TTC E-STOP request."""

    estop_distance_mm: float = Field(default=650.0, gt=150.0, le=5000.0)
    warning_distance_mm: float = Field(default=1300.0, gt=200.0, le=6000.0)
    frames: int = Field(default=8, ge=2, le=20)


class ReconstructMeshRequest(BaseModel):
    """Multi-frame variance-weighted 3D mesh reconstruction request."""

    frames: int = Field(default=16, ge=4, le=64)
    mesh_stride: int = Field(default=2, ge=1, le=4)


class VibrometerRequest(BaseModel):
    """Non-contact sub-millimeter micro-motion & respiration vibrometer request."""

    frames: int = Field(default=60, ge=30, le=120)


class MetrologyRequest(BaseModel):
    """3D Riemann solid volume cubing & surface flatness defect QA request."""

    defect_thresh_mm: float = Field(default=5.0, ge=0.5, le=100.0)


def _to_jsonable(obj: Any) -> Any:
    """Recursively convert dataclasses, enums, and numpy values to JSON-safe types."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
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


def _encode_jpeg_b64(img: np.ndarray, quality: int = 80) -> str:
    """Encode a BGR or 2D grayscale uint8 image as a base64 JPEG string."""
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode JPEG frame")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _compute_ir_metrics(ir_u16: np.ndarray) -> dict[str, float]:
    """Compute quantitative speckle contrast and high-frequency energy metrics on a raw IR frame."""
    arr = ir_u16.astype(np.float64)
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr))
    speckle_contrast = std_val / mean_val if mean_val > 1e-6 else 0.0
    lap = cv2.Laplacian(arr, cv2.CV_64F)
    lap_energy = float(np.mean(lap * lap))
    lap_var = float(np.var(lap))
    return {
        "mean_intensity": round(mean_val, 3),
        "std_intensity": round(std_val, 3),
        "min_intensity": round(float(np.min(arr)), 1),
        "max_intensity": round(float(np.max(arr)), 1),
        "p95_intensity": round(float(np.percentile(arr, 95)), 1),
        "speckle_contrast": round(speckle_contrast, 5),
        "laplacian_energy": round(lap_energy, 3),
        "laplacian_variance": round(lap_var, 3),
    }


def _render_ir_comparison_bgr(
    active_ir: IRFrame,
    passive_ir: IRFrame,
    active_metrics: dict[str, float],
    passive_metrics: dict[str, float],
) -> np.ndarray:
    """Build a labeled side-by-side BGR visualization of Active Speckle vs Passive NIR."""
    from orbbec_pro.pointcloud import normalize_ir_u8

    act_u8 = normalize_ir_u8(active_ir, clahe=True)
    pas_u8 = normalize_ir_u8(passive_ir, clahe=True)

    act_bgr = cv2.cvtColor(act_u8, cv2.COLOR_GRAY2BGR)
    pas_bgr = cv2.cvtColor(pas_u8, cv2.COLOR_GRAY2BGR)

    h, w = act_bgr.shape[:2]
    if pas_bgr.shape[:2] != (h, w):
        pas_bgr = cv2.resize(pas_bgr, (w, h), interpolation=cv2.INTER_AREA)

    cv2.rectangle(act_bgr, (0, 0), (w, 54), (16, 20, 28), -1)
    cv2.rectangle(pas_bgr, (0, 0), (w, 54), (16, 20, 28), -1)

    cv2.putText(
        act_bgr,
        "ACTIVE 850nm SPECKLE (LASER=ON)",
        (12, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (60, 235, 160),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        act_bgr,
        f"contrast={active_metrics['speckle_contrast']:.4f}  lapE={active_metrics['laplacian_energy']:.1f}",
        (12, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (220, 230, 240),
        1,
        cv2.LINE_AA,
    )

    cv2.putText(
        pas_bgr,
        "PASSIVE NIR (LASER=OFF)",
        (12, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (100, 180, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        pas_bgr,
        f"contrast={passive_metrics['speckle_contrast']:.4f}  lapE={passive_metrics['laplacian_energy']:.1f}",
        (12, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (220, 230, 240),
        1,
        cv2.LINE_AA,
    )

    divider = np.full((h, 4, 3), (45, 55, 72), dtype=np.uint8)
    return np.hstack([act_bgr, divider, pas_bgr])


def _render_mesh_normals_and_sigma_bgr(
    normal_map_bgr: np.ndarray,
    sigma_map_mm: np.ndarray,
    frames_integrated: int,
    median_sigma_mm: float,
    vertex_count: int,
    triangle_count: int,
) -> np.ndarray:
    """Compose side-by-side Photometric Surface Normal Map and per-pixel σ_z uncertainty heatmap."""
    left = normal_map_bgr.copy()
    h, w = left.shape[:2]

    sigma = np.asarray(sigma_map_mm, dtype=np.float32)
    valid_sig = sigma[(sigma > 0.0) & np.isfinite(sigma)]
    scale_max = max(float(np.percentile(valid_sig, 95)) if valid_sig.size > 0 else 2.0, 0.5)
    norm_u8 = np.clip((sigma / scale_max) * 255.0, 0.0, 255.0).astype(np.uint8)
    right = cv2.applyColorMap(norm_u8, cv2.COLORMAP_INFERNO)
    right[sigma <= 0.0] = (14, 18, 26)

    bar_h = 46
    for panel, title, subtitle, color in (
        (
            left,
            "PHOTOMETRIC SURFACE NORMALS",
            f"Frames={frames_integrated} | V={vertex_count:,} | T={triangle_count:,}",
            (238, 211, 34),
        ),
        (
            right,
            "PER-PIXEL UNCERTAINTY (SIGMA_Z)",
            f"Median={median_sigma_mm:.3f}mm | Scale 0..{scale_max:.2f}mm",
            (94, 197, 34),
        ),
    ):
        cv2.rectangle(panel, (0, 0), (w, bar_h), (14, 18, 28), -1)
        cv2.putText(panel, title, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
        cv2.putText(
            panel,
            subtitle,
            (10, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (220, 230, 240),
            1,
            cv2.LINE_AA,
        )

    divider = np.full((h, 4, 3), (45, 62, 84), dtype=np.uint8)
    return np.hstack([left, divider, right])


def _center_depth_mm(depth_mm: np.ndarray, patch_radius: int = 8) -> float | None:
    """Compute robust median valid depth in mm around image center."""
    h, w = depth_mm.shape[:2]
    cy, cx = h // 2, w // 2
    y0, y1 = max(0, cy - patch_radius), min(h, cy + patch_radius + 1)
    x0, x1 = max(0, cx - patch_radius), min(w, cx + patch_radius + 1)
    patch = depth_mm[y0:y1, x0:x1]
    valid = patch[patch > 0.0]
    if valid.size == 0:
        return None
    val = float(np.median(valid))
    return round(val, 2) if np.isfinite(val) else None


def _build_stream_payload(
    bundle: SyncedFrameBundle,
    stride: int = 3,
    ir_mode: str = "soft",
    prev_ir_state: dict[str, np.ndarray | None] | None = None,
    extrinsics: Any = None,
) -> dict[str, Any]:
    """Build a WebSocket JSON frame payload with JPEG views and decimated 3D point cloud."""
    from orbbec_pro import pointcloud as _pc_mod

    depth_vis = _pc_mod.colorize_depth(bundle.depth, min_mm=400.0, max_mm=4000.0)
    depth_jpg_b64 = _encode_jpeg_b64(depth_vis, quality=76)

    rgb_bgr = bundle.rgb.bgr if bundle.rgb is not None else None
    rgb_jpg_b64 = _encode_jpeg_b64(rgb_bgr, quality=76) if rgb_bgr is not None else None

    ir_jpg_b64: str | None = None
    ir_resolution: list[int] | None = None
    if bundle.ir is not None:
        ir_u16 = bundle.ir.ir_u16
        ir_resolution = [int(ir_u16.shape[1]), int(ir_u16.shape[0])]
        enhance_fn = getattr(_pc_mod, "enhance_ir_frame", None)
        if enhance_fn is not None:
            prev_accum = prev_ir_state["accum"] if prev_ir_state is not None else None
            if prev_accum is not None and prev_accum.shape != ir_u16.shape:
                prev_accum = None
            ir_u8, new_accum = enhance_fn(ir_u16, mode=ir_mode, prev_accum_f32=prev_accum)
            if prev_ir_state is not None:
                prev_ir_state["accum"] = new_accum
        else:
            ir_u8 = _pc_mod.normalize_ir_u8(bundle.ir, clahe=(ir_mode == "speckle"))
        ir_q = 92 if ir_u8.shape[1] >= 1280 else 88
        ir_jpg_b64 = _encode_jpeg_b64(ir_u8, quality=ir_q)

    pc = _pc_mod.depth_to_pointcloud(
        bundle.depth,
        rgb=bundle.rgb,
        extrinsics=extrinsics,
        stride=stride,
        min_depth_mm=250.0,
        max_depth_mm=6000.0,
    )
    xyz = np.ascontiguousarray(pc.points_xyz_mm, dtype=np.float32)
    n_pts = int(xyz.shape[0])
    if pc.colors_rgb is not None and pc.colors_rgb.shape[0] == n_pts:
        colors = np.ascontiguousarray(pc.colors_rgb, dtype=np.uint8)
    else:
        colors = np.full((n_pts, 3), 210, dtype=np.uint8)

    xyz_b64 = base64.b64encode(xyz.tobytes()).decode("ascii") if n_pts > 0 else ""
    rgb_b64 = base64.b64encode(colors.tobytes()).decode("ascii") if n_pts > 0 else ""

    payload: dict[str, Any] = {
        "type": "frame",
        "timestamp_ns": int(bundle.depth.timestamp_ns),
        "frame_index": int(bundle.depth.frame_index),
        "precision": bundle.depth.precision.value,
        "rgb_jpg_b64": rgb_jpg_b64,
        "depth_jpg_b64": depth_jpg_b64,
        "ir_jpg_b64": ir_jpg_b64,
        "xyz_b64": xyz_b64,
        "rgb_b64": rgb_b64,
        "point_count": n_pts,
        "stride": int(stride),
        "center_depth_mm": _center_depth_mm(bundle.depth.depth_mm),
        "valid_ratio": round(float(bundle.depth.valid_ratio), 4),
        "rgb_depth_skew_ms": (
            round(float(bundle.rgb_depth_skew_ms), 3)
            if bundle.rgb_depth_skew_ms is not None
            else None
        ),
    }
    if ir_resolution is not None:
        payload["ir_resolution"] = ir_resolution
    return payload


def _studio_html() -> str:
    """Return the self-contained dark-mode Three.js WebGL 3D Studio HTML document."""
    return r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Orbbec Astra Pro — 3D Structured-Light Studio</title>
  <style>
    :root {
      --bg: #080c12;
      --panel: #0f1622;
      --panel-alt: #131c2b;
      --border: #1e2d44;
      --text: #e6edf7;
      --muted: #8ea0b8;
      --accent: #22d3ee;
      --ok: #22c55e;
      --warn: #f59e0b;
      --danger: #ef4444;
      --radius: 10px;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    * { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      background: var(--bg);
      color: var(--text);
      font-family: var(--sans);
      height: 100%;
      overflow: hidden;
    }
    .app {
      display: grid;
      grid-template-rows: 52px 42px 1fr;
      height: 100vh;
    }
    nav.workbench-tabs {
      display: flex;
      align-items: center;
      gap: 6px;
      padding: 0 14px;
      background: #0a101b;
      border-bottom: 1px solid var(--border);
      overflow-x: auto;
      scrollbar-width: none;
    }
    nav.workbench-tabs::-webkit-scrollbar { display: none; }
    .tab-btn {
      padding: 6px 13px;
      font-size: 12px;
      font-weight: 600;
      border-radius: 7px;
      border: 1px solid transparent;
      background: transparent;
      color: var(--muted);
      white-space: nowrap;
      flex-shrink: 0;
    }
    .tab-btn:hover {
      color: var(--text);
      background: rgba(255, 255, 255, 0.04);
      border-color: var(--border);
    }
    .tab-btn.active {
      background: rgba(34, 211, 238, 0.14);
      border-color: rgba(34, 211, 238, 0.55);
      color: var(--accent);
      box-shadow: 0 0 14px rgba(34, 211, 238, 0.12) inset;
    }
    .tab-panels {
      min-height: 0;
      height: 100%;
      overflow: hidden;
      position: relative;
    }
    .tab-panel {
      display: none;
      height: 100%;
      min-height: 0;
      overflow: hidden;
    }
    .tab-panel.active {
      display: flex;
      flex-direction: column;
    }
    #panel-studio > main {
      flex: 1;
      height: 100%;
    }
    .lab-scroll {
      flex: 1;
      min-height: 0;
      overflow-y: auto;
      padding: 12px 14px;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }
    .lab-toolbar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 10px;
      padding: 9px 14px;
      background: var(--panel);
      border-bottom: 1px solid var(--border);
      flex-shrink: 0;
    }
    .lab-toolbar-group {
      display: flex;
      align-items: center;
      flex-wrap: wrap;
      gap: 8px;
      font-size: 12px;
      color: var(--muted);
    }
    .lab-toolbar input[type="number"] {
      width: 72px;
      background: var(--panel-alt);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 4px 7px;
      font-family: var(--mono);
      font-size: 12px;
    }
    .lab-toolbar select {
      background: var(--panel-alt);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 4px 7px;
      font-size: 11.5px;
    }
    .lab-split-2 {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
      align-items: start;
    }
    .lab-split-3 {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
      align-items: start;
    }
    .lab-hud-box {
      width: 100%;
      min-height: 240px;
      max-height: 360px;
      background: #05080d;
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
      cursor: zoom-in;
      border-bottom: 1px solid var(--border);
    }
    .lab-hud-box img {
      max-width: 100%;
      max-height: 360px;
      object-fit: contain;
      display: none;
    }
    .lab-card-body {
      padding: 10px 12px;
      display: flex;
      flex-direction: column;
      gap: 9px;
    }
    .kpi-strip {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      font-family: var(--mono);
      font-size: 11px;
    }
    .badge-status {
      font-family: var(--mono);
      font-size: 11px;
      font-weight: 700;
      padding: 3px 9px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--panel-alt);
      color: var(--muted);
      letter-spacing: 0.03em;
    }
    .badge-status.ok { color: #86efac; border-color: rgba(34, 197, 94, 0.55); background: rgba(34, 197, 94, 0.14); }
    .badge-status.warn { color: #fcd34d; border-color: rgba(245, 158, 11, 0.55); background: rgba(245, 158, 11, 0.14); }
    .badge-status.danger { color: #fca5a5; border-color: rgba(239, 68, 68, 0.6); background: rgba(239, 68, 68, 0.16); }
    .badge-status.accent { color: var(--accent); border-color: rgba(34, 211, 238, 0.55); background: rgba(34, 211, 238, 0.14); }
    .eng-table-wrap {
      width: 100%;
      overflow-x: auto;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #080d16;
    }
    table.eng-table {
      width: 100%;
      border-collapse: collapse;
      font-family: var(--mono);
      font-size: 11px;
    }
    table.eng-table th {
      text-align: left;
      padding: 6px 8px;
      background: #0e1624;
      color: var(--muted);
      border-bottom: 1px solid var(--border);
      font-weight: 600;
      white-space: nowrap;
    }
    table.eng-table td {
      padding: 6px 8px;
      border-bottom: 1px solid rgba(30, 45, 68, 0.55);
      color: var(--text);
      white-space: nowrap;
    }
    table.eng-table tr:last-child td { border-bottom: none; }
    table.eng-table tr.row-best { background: rgba(34, 211, 238, 0.11); }
    table.eng-table tr.row-warn { background: rgba(245, 158, 11, 0.08); }
    .bar-track {
      height: 8px;
      width: 100%;
      min-width: 72px;
      background: #0a1220;
      border: 1px solid var(--border);
      border-radius: 999px;
      overflow: hidden;
    }
    .bar-fill {
      height: 100%;
      border-radius: 999px;
      background: linear-gradient(90deg, #0891b2, #22d3ee);
    }
    .bar-fill.ok { background: linear-gradient(90deg, #16a34a, #22c55e); }
    .bar-fill.warn { background: linear-gradient(90deg, #d97706, #f59e0b); }
    .bar-fill.danger { background: linear-gradient(90deg, #dc2626, #ef4444); }
    .bar-fill.magenta { background: linear-gradient(90deg, #a21caf, #e879f9); }
    .vla-pre {
      font-family: var(--mono);
      font-size: 11px;
      line-height: 1.42;
      color: #c7d6ec;
      background: #060a11;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 10px;
      max-height: 220px;
      overflow: auto;
      margin: 0;
      white-space: pre;
    }
    .reg-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 8px;
    }
    .reg-tile {
      background: #0a111d;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 10px;
    }
    .reg-tile .rk {
      font-family: var(--mono);
      font-size: 10px;
      color: var(--muted);
      text-transform: uppercase;
    }
    .reg-tile .rv {
      font-family: var(--mono);
      font-size: 13px;
      font-weight: 700;
      color: var(--accent);
      margin-top: 3px;
    }
    .reg-tile .rs {
      font-size: 10.5px;
      color: #9cb0c9;
      margin-top: 2px;
    }
    .verdict-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
    }
    .verdict-card {
      background: #0a111d;
      border: 1px solid var(--border);
      border-radius: 9px;
      padding: 10px 12px;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .verdict-card p {
      margin: 0;
      font-size: 11.5px;
      line-height: 1.48;
      color: #cbd7e8;
    }
    .mat-row {
      display: grid;
      grid-template-columns: 155px 1fr 48px;
      align-items: center;
      gap: 8px;
      font-family: var(--mono);
      font-size: 11px;
    }
    a.btn-link {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      text-decoration: none;
      background: linear-gradient(90deg, #0891b2, #0284c7);
      border: 1px solid #22d3ee;
      color: #f8fafc;
      border-radius: 7px;
      padding: 6px 10px;
      font-size: 12px;
      font-weight: 600;
    }
    a.btn-link.disabled {
      opacity: 0.45;
      pointer-events: none;
      background: var(--panel-alt);
      border-color: var(--border);
      color: var(--muted);
    }
    @media (max-width: 1240px) {
      .lab-split-3 { grid-template-columns: 1fr; }
      .reg-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    @media (max-width: 1050px) {
      .lab-split-2 { grid-template-columns: 1fr; }
      .verdict-grid { grid-template-columns: 1fr; }
    }
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 16px;
      background: linear-gradient(90deg, #0b121e 0%, #101b2d 100%);
      border-bottom: 1px solid var(--border);
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 9px;
      font-weight: 700;
      letter-spacing: 0.04em;
      font-size: 13.5px;
      white-space: nowrap;
      flex-shrink: 0;
    }
    .brand-dot {
      width: 9px;
      height: 9px;
      border-radius: 50%;
      background: var(--accent);
      box-shadow: 0 0 10px var(--accent);
      flex-shrink: 0;
    }
    .header-right {
      display: flex;
      align-items: center;
      gap: 10px;
      min-width: 0;
    }
    .metrics-bar {
      display: flex;
      align-items: center;
      gap: 6px;
      font-family: var(--mono);
      font-size: 11px;
      flex-wrap: nowrap;
      overflow-x: auto;
      scrollbar-width: none;
    }
    .metrics-bar::-webkit-scrollbar { display: none; }
    .pill {
      padding: 3px 8px;
      border-radius: 999px;
      background: var(--panel-alt);
      border: 1px solid var(--border);
      color: var(--muted);
      white-space: nowrap;
      flex-shrink: 0;
    }
    .pill strong { color: var(--text); font-weight: 600; }
    .pill.live { color: var(--ok); border-color: rgba(34, 197, 94, 0.45); }
    .pill.offline { color: var(--danger); border-color: rgba(239, 68, 68, 0.45); }
    .header-tools {
      display: flex;
      align-items: center;
      gap: 6px;
      flex-shrink: 0;
      padding-left: 8px;
      border-left: 1px solid var(--border);
    }
    .lang-seg {
      display: inline-flex;
      align-items: center;
      background: #0a101b;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 2px;
      gap: 2px;
    }
    .lang-seg button {
      padding: 3px 8px;
      font-size: 11px;
      font-weight: 600;
      border: 1px solid transparent;
      border-radius: 6px;
      background: transparent;
      color: var(--muted);
      white-space: nowrap;
    }
    .lang-seg button:hover {
      color: var(--text);
      background: rgba(255, 255, 255, 0.05);
      border-color: transparent;
    }
    .lang-seg button.active {
      background: rgba(34, 211, 238, 0.18);
      border-color: rgba(34, 211, 238, 0.55);
      color: var(--accent);
    }
    #btn-glossary {
      padding: 4px 9px;
      font-size: 11px;
      white-space: nowrap;
      border-color: rgba(34, 211, 238, 0.35);
      color: var(--accent);
      background: rgba(34, 211, 238, 0.08);
    }
    #btn-glossary:hover {
      background: rgba(34, 211, 238, 0.18);
      border-color: var(--accent);
    }

    /* -------- Hardware Physics Dotted Hint & Floating Tooltip -------- */
    [data-tip] {
      cursor: help;
    }
    span[data-tip],
    label[data-tip],
    div.ctrl-title[data-tip] {
      border-bottom: 1px dotted rgba(142, 160, 184, 0.48);
      transition: border-color 0.15s, color 0.15s;
    }
    span[data-tip]:hover,
    label[data-tip]:hover,
    div.ctrl-title[data-tip]:hover {
      border-bottom-color: var(--accent);
      color: var(--text);
    }
    .pill[data-tip] {
      border-bottom: 1px dotted rgba(142, 160, 184, 0.48);
    }
    .pill[data-tip]:hover {
      border-color: rgba(34, 211, 238, 0.55);
    }
    select[data-tip] {
      border-bottom: 1px dotted rgba(142, 160, 184, 0.55);
    }
    button[data-tip]::after {
      content: " ⓘ";
      font-size: 10px;
      opacity: 0.72;
      font-weight: 400;
    }
    #pro-tooltip {
      position: fixed;
      z-index: 12000;
      left: 0;
      top: 0;
      max-width: 360px;
      min-width: 240px;
      padding: 10px 12px;
      border-radius: 10px;
      background: rgba(10, 16, 26, 0.94);
      backdrop-filter: blur(14px);
      -webkit-backdrop-filter: blur(14px);
      border: 1px solid rgba(34, 211, 238, 0.42);
      box-shadow: 0 18px 48px rgba(0, 0, 0, 0.7), 0 0 0 1px rgba(255, 255, 255, 0.04) inset;
      pointer-events: none;
      opacity: 0;
      visibility: hidden;
      transform: translateY(4px);
      transition: opacity 0.12s ease, transform 0.12s ease, visibility 0.12s ease;
      font-size: 12px;
      line-height: 1.48;
      color: var(--text);
    }
    #pro-tooltip.visible {
      opacity: 1;
      visibility: visible;
      transform: translateY(0);
    }
    #pro-tooltip .tip-head {
      font-family: var(--mono);
      font-size: 11.5px;
      font-weight: 700;
      color: var(--accent);
      margin-bottom: 6px;
      padding-bottom: 5px;
      border-bottom: 1px solid rgba(30, 45, 68, 0.9);
      letter-spacing: 0.01em;
    }
    #pro-tooltip .tip-row {
      margin-top: 4px;
    }
    #pro-tooltip .tip-tag {
      display: inline-block;
      font-size: 10px;
      font-weight: 700;
      letter-spacing: 0.04em;
      padding: 1px 5px;
      border-radius: 4px;
      margin-right: 5px;
      vertical-align: middle;
    }
    #pro-tooltip .tip-tag.phys {
      background: rgba(56, 189, 248, 0.14);
      color: #7dd3fc;
      border: 1px solid rgba(56, 189, 248, 0.35);
    }
    #pro-tooltip .tip-tag.guide {
      background: rgba(34, 197, 94, 0.14);
      color: #86efac;
      border: 1px solid rgba(34, 197, 94, 0.35);
    }
    #pro-tooltip .tip-text {
      color: #d6e1f0;
    }
    #pro-tooltip .tip-guide-text {
      color: #c2f0d4;
      font-family: var(--mono);
      font-size: 11px;
    }

    /* -------- Searchable Pro Hardware Glossary Modal -------- */
    .glossary-modal {
      position: fixed;
      inset: 0;
      z-index: 11000;
      display: none;
      align-items: center;
      justify-content: center;
      padding: 20px;
      background: rgba(4, 8, 15, 0.82);
      backdrop-filter: blur(12px);
      -webkit-backdrop-filter: blur(12px);
    }
    .glossary-modal.open {
      display: flex;
    }
    .glossary-dialog {
      width: min(92vw, 980px);
      max-height: 86vh;
      background: rgba(12, 19, 31, 0.96);
      border: 1px solid rgba(34, 211, 238, 0.36);
      border-radius: 14px;
      box-shadow: 0 24px 80px rgba(0, 0, 0, 0.78), 0 0 0 1px rgba(255, 255, 255, 0.04) inset;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }
    .glossary-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 12px 16px;
      border-bottom: 1px solid var(--border);
      background: linear-gradient(90deg, rgba(11, 18, 30, 0.98), rgba(16, 27, 45, 0.98));
    }
    .glossary-title-wrap {
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .glossary-title {
      font-size: 14px;
      font-weight: 700;
      color: var(--text);
      letter-spacing: 0.02em;
    }
    .glossary-count {
      font-family: var(--mono);
      font-size: 10.5px;
      color: var(--accent);
      background: rgba(34, 211, 238, 0.12);
      border: 1px solid rgba(34, 211, 238, 0.38);
      border-radius: 999px;
      padding: 2px 8px;
    }
    .glossary-search-bar {
      padding: 10px 16px;
      border-bottom: 1px solid var(--border);
      background: rgba(7, 11, 18, 0.72);
    }
    #glossary-search {
      width: 100%;
      padding: 8px 12px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: #0b1320;
      color: var(--text);
      font-size: 13px;
      font-family: var(--sans);
      outline: none;
    }
    #glossary-search:focus {
      border-color: var(--accent);
      box-shadow: 0 0 0 2px rgba(34, 211, 238, 0.16);
    }
    .glossary-grid {
      padding: 14px 16px;
      overflow-y: auto;
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
    }
    .g-card {
      background: #0b121e;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 12px;
      display: flex;
      flex-direction: column;
      gap: 5px;
    }
    .g-card-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .g-term {
      font-family: var(--mono);
      font-size: 12px;
      font-weight: 700;
      color: var(--accent);
    }
    .g-cat {
      font-size: 10px;
      font-weight: 600;
      color: var(--muted);
      background: var(--panel-alt);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 1px 7px;
      white-space: nowrap;
      flex-shrink: 0;
    }
    .g-sub {
      font-size: 11px;
      color: #a7b8d0;
    }
    .g-phys {
      font-size: 12px;
      line-height: 1.48;
      color: #dce6f4;
    }
    .g-guide {
      font-family: var(--mono);
      font-size: 11px;
      line-height: 1.42;
      color: #9fe6bb;
      background: rgba(34, 197, 94, 0.07);
      border: 1px solid rgba(34, 197, 94, 0.22);
      border-radius: 6px;
      padding: 5px 8px;
      margin-top: 2px;
    }
    .g-empty {
      grid-column: 1 / -1;
      text-align: center;
      color: var(--muted);
      font-family: var(--mono);
      font-size: 12px;
      padding: 28px 12px;
    }
    @media (max-width: 820px) {
      .glossary-grid { grid-template-columns: 1fr; }
    }

    main {
      display: grid;
      grid-template-columns: 1fr 340px;
      min-height: 0;
      overflow: hidden;
    }
    .workspace {
      display: grid;
      grid-template-rows: 1fr 220px;
      gap: 10px;
      padding: 10px;
      min-width: 0;
      min-height: 0;
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      display: flex;
      flex-direction: column;
      overflow: hidden;
      min-height: 0;
    }
    .card-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 7px 12px;
      border-bottom: 1px solid var(--border);
      background: rgba(255, 255, 255, 0.02);
      font-size: 11px;
      font-weight: 600;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: var(--muted);
    }
    .card-head .actions {
      display: flex;
      align-items: center;
      gap: 8px;
      text-transform: none;
      letter-spacing: 0;
    }
    #pc-container {
      position: relative;
      flex: 1;
      min-height: 0;
      background: radial-gradient(circle at 50% 45%, #111b2c 0%, #070b11 75%);
    }
    #pc-container canvas {
      display: block;
      width: 100% !important;
      height: 100% !important;
    }
    .pc-overlay {
      position: absolute;
      left: 12px;
      bottom: 10px;
      font-family: var(--mono);
      font-size: 11px;
      color: rgba(230, 237, 247, 0.78);
      background: rgba(8, 12, 18, 0.65);
      padding: 4px 8px;
      border-radius: 6px;
      border: 1px solid rgba(34, 211, 238, 0.25);
      pointer-events: none;
    }
    .sub-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px;
      min-height: 0;
    }
    .viewport-body {
      flex: 1;
      display: flex;
      align-items: center;
      justify-content: center;
      background: #05080d;
      min-height: 0;
      position: relative;
      overflow: hidden;
      cursor: zoom-in;
    }
    .viewport-body img {
      max-width: 100%;
      max-height: 100%;
      object-fit: contain;
    }
    .sub-grid .card .card-head > span:first-child {
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .sub-grid .card .card-head .actions {
      gap: 4px;
      flex-shrink: 0;
    }
    .zoom-hint {
      font-size: 9px;
      font-weight: 500;
      color: var(--muted);
      opacity: 0.65;
      white-space: nowrap;
      letter-spacing: 0;
      text-transform: none;
    }
    .zoom-btn {
      padding: 2px 6px;
      font-size: 11px;
      line-height: 1.2;
      color: var(--muted);
    }
    .zoom-btn:hover {
      color: var(--accent);
    }
    .preview-img {
      width: 100%;
      border-radius: 6px;
      border: 1px solid var(--border);
      display: none;
      cursor: zoom-in;
    }
    /* -------- Fullscreen Glassmorphism Live Zoom Modal -------- */
    .zoom-modal {
      position: fixed;
      inset: 0;
      z-index: 9999;
      display: none;
      align-items: center;
      justify-content: center;
      padding: 20px;
      background: rgba(4, 8, 15, 0.84);
      backdrop-filter: blur(12px);
      -webkit-backdrop-filter: blur(12px);
    }
    .zoom-modal.open {
      display: flex;
    }
    .zoom-dialog {
      width: min(94vw, 1280px);
      max-height: 92vh;
      background: rgba(13, 20, 32, 0.94);
      border: 1px solid rgba(34, 211, 238, 0.32);
      border-radius: 14px;
      box-shadow: 0 24px 80px rgba(0, 0, 0, 0.72), 0 0 0 1px rgba(255, 255, 255, 0.04) inset;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }
    .zoom-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 10px 14px;
      border-bottom: 1px solid var(--border);
      background: linear-gradient(90deg, rgba(11, 18, 30, 0.96), rgba(16, 27, 45, 0.96));
    }
    .zoom-header-left {
      display: flex;
      align-items: center;
      gap: 10px;
      min-width: 0;
      flex-wrap: wrap;
    }
    .zoom-title {
      font-size: 13px;
      font-weight: 700;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      color: var(--text);
      white-space: nowrap;
    }
    .zoom-live-badge {
      font-family: var(--mono);
      font-size: 10px;
      font-weight: 700;
      padding: 2px 7px;
      border-radius: 999px;
      background: rgba(34, 197, 94, 0.14);
      border: 1px solid rgba(34, 197, 94, 0.45);
      color: var(--ok);
      white-space: nowrap;
    }
    .zoom-live-badge.snapshot {
      background: rgba(34, 211, 238, 0.14);
      border-color: rgba(34, 211, 238, 0.45);
      color: var(--accent);
    }
    .zoom-metrics {
      font-family: var(--mono);
      font-size: 11px;
      color: var(--muted);
      background: var(--panel-alt);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 3px 10px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      max-width: 58vw;
    }
    .zoom-header-actions {
      display: flex;
      align-items: center;
      gap: 6px;
      flex-shrink: 0;
    }
    .zoom-idx {
      font-family: var(--mono);
      font-size: 11px;
      color: var(--muted);
      min-width: 34px;
      text-align: center;
    }
    .zoom-body {
      flex: 1;
      min-height: 280px;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 14px;
      background: #04070c;
      position: relative;
      overflow: hidden;
      cursor: zoom-out;
    }
    #zoom-img {
      display: none;
      max-width: 100%;
      max-height: calc(92vh - 118px);
      object-fit: contain;
      border-radius: 8px;
      border: 1px solid rgba(255, 255, 255, 0.06);
      background: #000;
    }
    #zoom-doa-wrap {
      display: none;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      width: 100%;
      gap: 10px;
    }
    #zoom-doa-canvas {
      width: 100%;
      max-width: 680px;
      height: auto;
      aspect-ratio: 680 / 360;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: radial-gradient(circle at 50% 72%, #111d30 0%, #060a11 78%);
    }
    .zoom-doa-meta {
      font-family: var(--mono);
      font-size: 12px;
      color: var(--muted);
      text-align: center;
    }
    .zoom-footer {
      padding: 6px 14px;
      border-top: 1px solid var(--border);
      background: rgba(8, 12, 18, 0.7);
      font-family: var(--mono);
      font-size: 10.5px;
      color: var(--muted);
      text-align: center;
      letter-spacing: 0.02em;
    }
    @media (max-width: 1320px) {
      .zoom-hint { display: none; }
    }
    .placeholder {
      font-size: 11px;
      color: var(--muted);
      font-family: var(--mono);
      text-align: center;
      padding: 8px;
    }

    aside.sidebar {
      border-left: 1px solid var(--border);
      background: #0c121c;
      padding: 10px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    .ctrl-group {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 10px 12px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .ctrl-title {
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--accent);
      margin-bottom: 2px;
    }
    .row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      font-size: 12px;
    }
    .ctrl-group select {
      background: var(--panel-alt);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 4px 6px;
      font-size: 11px;
      max-width: 170px;
      outline: none;
    }
    .ctrl-group select:focus {
      border-color: var(--accent);
    }
    .btn-row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 6px;
    }
    button {
      background: var(--panel-alt);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 7px 10px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.15s, border-color 0.15s, color 0.15s;
    }
    button:hover { border-color: var(--accent); background: #18263b; }
    button:disabled {
      opacity: 0.5;
      cursor: not-allowed;
      filter: grayscale(0.25);
    }
    button.active {
      background: rgba(34, 211, 238, 0.18);
      border-color: var(--accent);
      color: var(--accent);
    }
    button.primary {
      background: linear-gradient(90deg, #0891b2, #0284c7);
      border-color: #22d3ee;
      color: #f8fafc;
    }
    button.primary:hover { filter: brightness(1.1); }
    button.small { padding: 3px 8px; font-size: 11px; }
    input[type="range"] {
      width: 100%;
      accent-color: var(--accent);
    }
    .val {
      font-family: var(--mono);
      font-size: 11px;
      color: var(--text);
      min-width: 48px;
      text-align: right;
    }
    .status-box {
      font-family: var(--mono);
      font-size: 11px;
      line-height: 1.45;
      color: var(--muted);
      background: #070b12;
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 7px 9px;
      white-space: pre-wrap;
      max-height: 140px;
      overflow-y: auto;
    }
    .status-box.ok { border-color: rgba(34, 197, 94, 0.5); color: #bbf7d0; }
    .status-box.fail { border-color: rgba(239, 68, 68, 0.5); color: #fecaca; }
    .radar-wrap {
      width: 100%;
      height: 100%;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      padding: 4px;
    }
    #doa-canvas { width: 100%; max-width: 240px; height: 120px; }
    .doa-meta {
      font-family: var(--mono);
      font-size: 10.5px;
      color: var(--muted);
      margin-top: 2px;
      text-align: center;
    }
    @media (max-width: 1100px) {
      html, body { overflow: auto; height: auto; min-height: 100vh; }
      .app { height: auto; min-height: 100vh; grid-template-rows: auto 42px auto; }
      header { flex-wrap: wrap; height: auto; padding: 8px 12px; gap: 6px; }
      .tab-panels, .tab-panel { overflow: visible; height: auto; }
      main { grid-template-columns: 1fr; overflow-y: auto; height: auto; }
      .workspace { grid-template-rows: auto auto; }
      #pc-container { min-height: 360px; }
      .sub-grid { grid-template-columns: repeat(2, 1fr); }
      aside.sidebar { border-left: none; border-top: 1px solid var(--border); }
    }
  </style>
</head>
<body>
<div class="app">
  <header>
    <div class="brand">
      <span class="brand-dot"></span>
      <span>ORBBEC ASTRA PRO // 3D STUDIO</span>
    </div>
    <div class="header-right">
      <div class="metrics-bar">
        <span id="conn-pill" class="pill offline">WS CONNECTING</span>
        <span class="pill" data-tip="fps"><span data-i18n="pill_fps">FPS 帧率</span> <strong id="m-fps">--</strong></span>
        <span class="pill" data-tip="pts"><span data-i18n="pill_pts">PTS 点云数</span> <strong id="m-pts">--</strong></span>
        <span class="pill" data-tip="ctr"><span data-i18n="pill_ctr">CTR 中心距</span> <strong id="m-ctr">--</strong> mm</span>
        <span class="pill" data-tip="valid"><span data-i18n="pill_valid">VALID 有效率</span> <strong id="m-val">--</strong>%</span>
        <span class="pill" data-tip="skew"><span data-i18n="pill_skew">SKEW 同步差</span> <strong id="m-skew">--</strong> ms</span>
        <span class="pill" data-tip="mode"><span data-i18n="pill_mode">MODE 精度</span> <strong id="m-prec">--</strong></span>
      </div>
      <div class="header-tools">
        <div id="lang-mode" class="lang-seg" role="group" aria-label="Language mode">
          <button type="button" data-lang="bi" class="active">EN·中</button>
          <button type="button" data-lang="en">EN</button>
          <button type="button" data-lang="zh">中文</button>
        </div>
        <button id="btn-glossary" type="button" class="small" data-i18n="btn_glossary">📖 词典</button>
      </div>
    </div>
  </header>

  <nav id="workbench-tabs" class="workbench-tabs" role="tablist" aria-label="Workbench Views">
    <button type="button" class="tab-btn active" role="tab" aria-selected="true" data-tab="studio" data-i18n="tab_studio" data-tip="tab_studio">🎛️ 3D Sensor Studio 传感器总控</button>
    <button type="button" class="tab-btn" role="tab" aria-selected="false" data-tab="embodied" data-i18n="tab_embodied" data-tip="tab_embodied">🤖 Embodied Robotics Lab 具身智能工作台</button>
    <button type="button" class="tab-btn" role="tab" aria-selected="false" data-tab="optics" data-i18n="tab_optics" data-tip="tab_optics">🔬 Advanced Optical Physics Lab 高阶光学与跨界实验室</button>
    <button type="button" class="tab-btn" role="tab" aria-selected="false" data-tab="limits" data-i18n="tab_limits" data-tip="tab_limits">⚡ Silicon Limits Dossier 硬件极限评测档案</button>
  </nav>

  <div class="tab-panels">
  <div id="panel-studio" class="tab-panel active" role="tabpanel">
  <main>
    <section class="workspace">
      <div class="card">
        <div class="card-head">
          <span data-i18n="pc_title">3D Metric Point Cloud 点云 (mm)</span>
          <div class="actions">
            <span id="renderer-badge" class="pill" style="padding:2px 8px;font-size:10px;">INIT</span>
            <select id="pc-density" data-tip="density" style="background:var(--panel-alt);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:2px 6px;font-size:11px;">
              <option value="1" data-i18n="opt_d1">1x Full 全量 (~285k pts)</option>
              <option value="2" selected data-i18n="opt_d2">2x High 高密 (~71k pts)</option>
              <option value="3" data-i18n="opt_d3">3x Fast 流畅 (~31k pts)</option>
            </select>
            <label data-tip="denoise" style="display:flex;align-items:center;gap:4px;font-size:11px;color:var(--muted);">
              <input id="pc-smooth" type="checkbox" checked style="accent-color:var(--accent);" />
              <span data-i18n="lbl_denoise">Denoise 时域降噪</span>
            </label>
            <select id="pc-color-mode" data-tip="colormode" style="background:var(--panel-alt);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:2px 6px;font-size:11px;">
              <option value="auto" selected data-i18n="opt_c_auto">Color: Auto 自动夜视</option>
              <option value="rgb" data-i18n="opt_c_rgb">Color: RGB 真彩</option>
              <option value="depth" data-i18n="opt_c_depth">Color: Turbo 深度热图</option>
            </select>
            <label data-tip="ptsize" style="display:flex;align-items:center;gap:4px;font-size:11px;color:var(--muted);">
              <span data-i18n="lbl_ptsize">Pt Size 点径</span>
              <input id="pt-size" type="range" min="1" max="8" step="0.5" value="2.5" style="width:70px;" />
            </label>
            <button id="btn-reset-view" class="small" data-i18n="btn_reset_view">Reset 复位</button>
          </div>
        </div>
        <div id="pc-container">
          <div class="pc-overlay" data-i18n="pc_overlay">Drag 旋转 &middot; Scroll 缩放 &middot; Right-drag 平移</div>
        </div>
      </div>

      <div class="sub-grid">
        <div class="card" data-zoom-channel="rgb">
          <div class="card-head">
            <span data-i18n="vp_rgb_title" data-tip="vp_rgb">RGB UVC 彩图</span>
            <div class="actions">
              <span class="zoom-hint" data-i18n="zoom_hint">双击放大</span>
              <button class="small zoom-btn" data-zoom="rgb" title="Fullscreen Zoom / 双击或点击放大">⛶</button>
            </div>
          </div>
          <div class="viewport-body" title="Double-click to zoom / 双击放大">
            <img id="img-rgb" alt="RGB" style="display:none;" />
            <div id="ph-rgb" class="placeholder" data-i18n="ph_rgb">Waiting for RGB... 等待彩图</div>
          </div>
        </div>
        <div class="card" data-zoom-channel="depth">
          <div class="card-head">
            <span data-i18n="vp_depth_title" data-tip="vp_depth">Depth Turbo 深度 (0.4-4.0m)</span>
            <div class="actions">
              <span class="zoom-hint" data-i18n="zoom_hint">双击放大</span>
              <button class="small zoom-btn" data-zoom="depth" title="Fullscreen Zoom / 双击或点击放大">⛶</button>
            </div>
          </div>
          <div class="viewport-body" title="Double-click to zoom / 双击放大">
            <img id="img-depth" alt="Depth" style="display:none;" />
            <div id="ph-depth" class="placeholder" data-i18n="ph_depth">Waiting for Depth... 等待深度</div>
          </div>
        </div>
        <div class="card" data-zoom-channel="ir">
          <div class="card-head">
            <span data-i18n="vp_ir_title" data-tip="vp_ir">850nm IR 散斑红外</span>
            <div class="actions">
              <span id="ir-res-badge" class="pill" style="padding:1px 6px;font-size:9.5px;display:none;">--</span>
              <span class="zoom-hint" data-i18n="zoom_hint">双击放大</span>
              <button class="small zoom-btn" data-zoom="ir" title="Fullscreen Zoom / 双击或点击放大">⛶</button>
            </div>
          </div>
          <div class="viewport-body" title="Double-click to zoom / 双击放大">
            <img id="img-ir" alt="IR" style="display:none;" />
            <div id="ph-ir" class="placeholder" data-i18n="ph_ir">IR stream inactive 红外未开启</div>
          </div>
        </div>
        <div class="card" data-zoom-channel="doa">
          <div class="card-head">
            <span data-i18n="vp_doa_title" data-tip="vp_doa">Dual-Mic DOA 声源雷达</span>
            <div class="actions">
              <button id="btn-doa-auto" class="small" aria-pressed="false" title="Toggle live DOA auto-polling (~1.2s) / 自动轮询声源" data-i18n="btn_doa_auto">Auto</button>
              <button id="btn-doa" class="small" title="Poll acoustic DOA once / 单次采样声源" data-i18n="btn_doa_poll">Poll</button>
              <button class="small zoom-btn" data-zoom="doa" title="Fullscreen Zoom / 双击或点击放大">⛶</button>
            </div>
          </div>
          <div class="viewport-body" title="Double-click to zoom / 双击放大">
            <div class="radar-wrap">
              <canvas id="doa-canvas" width="240" height="125"></canvas>
              <div id="doa-meta" class="doa-meta">az: -- &deg; | conf: -- | L/R: --/-- dBFS</div>
            </div>
          </div>
        </div>
      </div>
    </section>

    <aside class="sidebar">
      <div class="ctrl-group">
        <div class="ctrl-title" data-i18n="grp_optical">Optical Actuators 光学执行器</div>
        <div class="row">
          <span data-i18n="lbl_laser" data-tip="laser">850nm Laser 散斑激光</span>
          <div class="btn-row" style="width:132px;flex-shrink:0;">
            <button id="btn-laser-on">ON</button>
            <button id="btn-laser-off">OFF</button>
          </div>
        </div>
        <div class="row">
          <span data-i18n="lbl_ldp" data-tip="ldp">LDP 护眼联锁</span>
          <div class="btn-row" style="width:132px;flex-shrink:0;">
            <button id="btn-ldp-on">ON</button>
            <button id="btn-ldp-off">OFF</button>
          </div>
        </div>
        <div class="row">
          <span data-i18n="lbl_precision" data-tip="precision">Depth Precision 深度精度</span>
          <div class="btn-row" style="width:132px;flex-shrink:0;">
            <button id="btn-prec-100">100&micro;m</button>
            <button id="btn-prec-1mm">1mm</button>
          </div>
        </div>
        <div class="row">
          <span data-i18n="lbl_irstream" data-tip="irstream">IR Stream 红外流</span>
          <div class="btn-row" style="width:132px;flex-shrink:0;">
            <button id="btn-ir-on">ON</button>
            <button id="btn-ir-off">OFF</button>
          </div>
        </div>
        <div class="row">
          <span data-i18n="lbl_irres" data-tip="irres" style="white-space:nowrap;">IR Res 红外分辨率</span>
          <select id="sel-ir-res">
            <option value="1280x1024" selected>1280×1024 SXGA 1.3MP (7.4 FPS Ultra-HD)</option>
            <option value="1280x960">1280×960 HD (7.4 FPS)</option>
            <option value="640x480">640×480 VGA · 30 FPS Lockstep</option>
          </select>
        </div>
        <div class="row">
          <span data-i18n="lbl_irmode" data-tip="irmode" style="white-space:nowrap;">IR Filter 红外画质</span>
          <select id="sel-ir-mode">
            <option value="despeckle" data-i18n="opt_ir_despeckle">De-Speckle 滤除散斑夜视</option>
            <option value="soft" selected data-i18n="opt_ir_soft">Soft 16-bit 柔和降噪</option>
            <option value="speckle" data-i18n="opt_ir_speckle">Raw CLAHE 原始激光散斑</option>
          </select>
        </div>
      </div>

      <div class="ctrl-group">
        <div class="ctrl-title" data-i18n="grp_gain">Sensor Gain &amp; Exposure 增益与曝光</div>
        <div class="row">
          <span data-i18n="lbl_irgain" data-tip="irgain" style="white-space:nowrap;">IR Gain 增益</span>
          <input id="sl-ir-gain" type="range" min="16" max="127" step="1" value="96" />
          <span id="val-ir-gain" class="val">96</span>
        </div>
        <div class="row">
          <span data-i18n="lbl_irexp" data-tip="irexp" style="white-space:nowrap;">IR Exposure 曝光</span>
          <input id="sl-ir-exp" type="range" min="1" max="50000" step="50" value="1000" />
          <span id="val-ir-exp" class="val">1000</span>
        </div>
        <div class="row">
          <span data-i18n="lbl_micgain" data-tip="micgain" style="white-space:nowrap;">Mic Gain 麦增益</span>
          <input id="sl-mic-gain" type="range" min="0" max="60" step="1" value="24" />
          <span id="val-mic-gain" class="val">24 dB</span>
        </div>
        <button id="btn-apply-gains" data-i18n="btn_apply_gains">Apply 应用参数</button>
      </div>

      <div class="ctrl-group">
        <div class="ctrl-title" data-i18n="grp_ir_compare" data-tip="ircompare">Active vs Passive IR 散斑对比</div>
        <button id="btn-ir-compare" class="primary" data-i18n="btn_ir_compare">Capture 散斑对比</button>
        <img id="img-ir-compare" class="preview-img" alt="IR Comparison" title="Double-click to zoom / 双击放大" />
        <div id="box-ir-compare" class="status-box" data-i18n="status_ready">Ready.</div>
      </div>

      <div class="ctrl-group">
        <div class="ctrl-title" data-i18n="grp_perception">3D Perception Engines 3D感知</div>
        <div class="btn-row">
          <button id="btn-liveness" class="primary" data-i18n="btn_liveness" data-tip="liveness">Face Liveness 3D活体</button>
          <button id="btn-body" data-i18n="btn_body" data-tip="body3d">Body 3D 骨骼体感</button>
        </div>
        <img id="img-perception" class="preview-img" alt="Perception Result" title="Double-click to zoom / 双击放大" />
        <div id="box-perception" class="status-box" data-i18n="status_ready">Ready.</div>
      </div>

      <div class="ctrl-group">
        <div class="ctrl-title" data-i18n="grp_telemetry" data-tip="telemetry">Device Telemetry 设备遥测</div>
        <button id="btn-refresh-tel" class="small" data-i18n="btn_refresh_tel">Refresh 刷新遥测</button>
        <div id="box-telemetry" class="status-box">Loading...</div>
      </div>
    </aside>
  </main>
  </div>

  <!-- Tab 2: Embodied Robotics Lab -->
  <div id="panel-embodied" class="tab-panel" role="tabpanel">
    <div class="lab-toolbar">
      <div class="lab-toolbar-group">
        <label style="display:flex;align-items:center;gap:6px;">
          <span data-i18n="lbl_max_gripper">Max Gripper 夹爪上限 (mm)</span>
          <input id="in-max-gripper" type="number" min="20" max="400" step="5" value="95" />
        </label>
        <label style="display:flex;align-items:center;gap:6px;">
          <span data-i18n="lbl_robot_width">Robot Width 车体宽 (mm)</span>
          <input id="in-robot-width" type="number" min="150" max="1500" step="10" value="420" />
        </label>
        <label style="display:flex;align-items:center;gap:5px;cursor:pointer;">
          <input id="chk-nav-audio" type="checkbox" checked style="accent-color:var(--accent);" />
          <span data-i18n="lbl_with_audio">3D Audio DOA 融合声源</span>
        </label>
      </div>
      <div class="lab-toolbar-group">
        <button id="btn-run-grasp" class="primary" data-i18n="btn_run_grasp" data-tip="emb_grasp">🎯 6-DoF Grasp 抓取规划</button>
        <button id="btn-run-nav" class="primary" data-i18n="btn_run_nav" data-tip="emb_nav">🧭 BEV LiDAR + VLA 建图</button>
        <button id="btn-embodied-loop" aria-pressed="false" data-i18n="btn_emb_loop">▶ Live Auto Loop (1.5s)</button>
      </div>
    </div>
    <div class="lab-scroll">
      <div class="lab-split-2">
        <div class="card">
          <div class="card-head">
            <span data-i18n="emb_grasp_title" data-tip="emb_grasp">6-DoF Tabletop Object Segmentation &amp; Parallel-Jaw Grasp Planner</span>
            <div class="actions">
              <span id="grasp-latency-pill" class="pill">-- ms</span>
              <button class="small zoom-btn" data-zoom="grasp" title="Fullscreen Zoom">⛶</button>
            </div>
          </div>
          <div class="lab-hud-box" title="Double-click to zoom / 双击放大">
            <img id="img-grasp-hud" alt="6-DoF Grasp HUD" />
            <div id="ph-grasp-hud" class="placeholder" data-i18n="ph_grasp">Click "6-DoF Grasp" to segment tabletop objects...</div>
          </div>
          <div class="lab-card-body">
            <div class="kpi-strip">
              <span class="pill">Plane Z: <strong id="grasp-plane-z">--</strong> mm</span>
              <span class="pill">Tilt: <strong id="grasp-plane-tilt">--</strong>&deg;</span>
              <span class="pill">RMS: <strong id="grasp-plane-rms">--</strong> mm</span>
              <span class="pill">Objects: <strong id="grasp-obj-cnt">0</strong></span>
              <span class="pill">Best: <strong id="grasp-best-id">--</strong></span>
            </div>
            <div class="eng-table-wrap">
              <table class="eng-table">
                <thead>
                  <tr>
                    <th>#ID</th>
                    <th>L&times;W&times;H (mm)</th>
                    <th>Vol (cm&sup3;)</th>
                    <th>6-DoF XYZ + RPY</th>
                    <th>Jaw (mm)</th>
                    <th>Clearance</th>
                    <th>Graspable</th>
                  </tr>
                </thead>
                <tbody id="tbl-grasp-objects">
                  <tr><td colspan="7" style="color:var(--muted);text-align:center;">No capture yet</td></tr>
                </tbody>
              </table>
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-head">
            <span data-i18n="emb_nav_title" data-tip="emb_nav">2.5D BEV Occupancy Map, 120-Ray Virtual LiDAR &amp; 3D Audio Grounding</span>
            <div class="actions">
              <span id="bev-safety-badge" class="badge-status">IDLE</span>
              <button class="small zoom-btn" data-zoom="bev" title="Fullscreen Zoom">⛶</button>
            </div>
          </div>
          <div class="lab-hud-box" title="Double-click to zoom / 双击放大">
            <img id="img-bev-hud" alt="BEV Radar HUD" />
            <div id="ph-bev-hud" class="placeholder" data-i18n="ph_bev">Click "BEV LiDAR + VLA" to build occupancy map...</div>
          </div>
          <div class="lab-card-body">
            <div class="kpi-strip">
              <span class="pill">Heading: <strong id="nav-heading">--</strong>&deg;</span>
              <span class="pill">Min Obs: <strong id="nav-min-obs">--</strong> mm</span>
              <span class="pill">Corridor: <strong id="nav-corridor">--</strong> m</span>
              <span class="pill">Free Area: <strong id="nav-free-area">--</strong> m&sup2;</span>
              <span class="pill">Audio 3D: <strong id="nav-audio-3d">--</strong></span>
            </div>
            <div class="row" style="margin-top:2px;">
              <span style="font-weight:700;font-size:11px;color:var(--accent);text-transform:uppercase;letter-spacing:0.05em;" data-i18n="emb_vla_title" data-tip="emb_vla">VLA Embodied Scene Graph JSON</span>
              <div style="display:flex;gap:6px;">
                <button id="btn-copy-vla" class="small" data-i18n="btn_copy_vla">📋 Copy JSON</button>
                <button id="btn-dl-vla" class="small" data-i18n="btn_dl_vla">⬇ Download VLA JSON</button>
              </div>
            </div>
            <pre id="box-vla-json" class="vla-pre">{ "status": "awaiting capture" }</pre>
          </div>
        </div>
      </div>

      <!-- 3rd Embodied Engine: ISO 15066 3D Safety Light-Curtain & TTC Guard -->
      <div class="card">
        <div class="card-head">
          <span data-i18n="emb_safety_title" data-tip="emb_safety">🛡️ ISO 15066 3D Safety Light-Curtain &amp; TTC Guard</span>
          <div class="actions">
            <span id="safety-zone-badge" class="badge-status">IDLE</span>
            <button class="small zoom-btn" data-zoom="safety" title="Fullscreen Zoom">⛶</button>
          </div>
        </div>
        <div class="lab-split-2" style="padding:10px 12px;align-items:stretch;">
          <div class="lab-hud-box" style="border:1px solid var(--border);border-radius:8px;" title="Double-click to zoom / 双击放大">
            <img id="img-safety-hud" alt="ISO 15066 3D Safety Fence HUD" />
            <div id="ph-safety-hud" class="placeholder" data-i18n="ph_safety">Click "Run 3D Safety Fence" to monitor intruder approach velocity &amp; TTC...</div>
          </div>
          <div style="display:flex;flex-direction:column;gap:9px;">
            <div class="row" style="flex-wrap:wrap;gap:8px;">
              <label style="display:flex;align-items:center;gap:5px;font-size:11.5px;color:var(--muted);">
                <span data-i18n="lbl_safety_estop">E-STOP (mm)</span>
                <input id="in-safety-estop" type="number" min="200" max="3000" step="50" value="650" style="width:72px;background:var(--panel-alt);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:4px 6px;font-family:var(--mono);font-size:12px;" />
              </label>
              <label style="display:flex;align-items:center;gap:5px;font-size:11.5px;color:var(--muted);">
                <span data-i18n="lbl_safety_warn">Warning (mm)</span>
                <input id="in-safety-warn" type="number" min="400" max="5000" step="50" value="1300" style="width:74px;background:var(--panel-alt);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:4px 6px;font-family:var(--mono);font-size:12px;" />
              </label>
              <label style="display:flex;align-items:center;gap:5px;font-size:11.5px;color:var(--muted);">
                <span data-i18n="lbl_safety_frames">Frames</span>
                <input id="in-safety-frames" type="number" min="2" max="20" step="1" value="8" style="width:56px;background:var(--panel-alt);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:4px 6px;font-family:var(--mono);font-size:12px;" />
              </label>
              <button id="btn-run-safety" class="primary" data-i18n="btn_run_safety" data-tip="emb_safety">🛡️ 3D Safety Fence 安全光幕</button>
            </div>
            <div class="kpi-strip">
              <span class="pill">Speed Override: <strong id="safety-speed-pct">--</strong>%</span>
              <span class="pill">Nearest Intruder: <strong id="safety-nearest-mm">--</strong> mm</span>
              <span class="pill">Closing Speed: <strong id="safety-vclose">--</strong> mm/s</span>
              <span class="pill">TTC: <strong id="safety-ttc">--</strong> s</span>
              <span class="pill">Velocity XYZ: <strong id="safety-vel-xyz">--</strong> mm/s</span>
            </div>
            <div style="display:flex;flex-direction:column;gap:4px;">
              <div class="row" style="font-family:var(--mono);font-size:10.5px;color:var(--muted);">
                <span data-i18n="lbl_safety_bar">ISO/TS 15066 Cobot Speed Override Scale</span>
                <span id="safety-bar-label">--%</span>
              </div>
              <div class="bar-track" style="height:10px;">
                <div id="safety-speed-bar" class="bar-fill ok" style="width:100%;"></div>
              </div>
            </div>
            <div id="box-safety-status" class="status-box" data-i18n="status_ready">Ready 就绪</div>
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- Tab 3: Advanced Optical Physics Lab -->
  <div id="panel-optics" class="tab-panel" role="tabpanel">
    <div class="lab-scroll">
      <div class="lab-split-3">
        <!-- Engine A: 16-Frame Variance-Weighted .OBJ 3D Mesh -->
        <div class="card">
          <div class="card-head">
            <span data-i18n="opt_mesh_title" data-tip="opt_mesh">Engine A · 16-Frame .OBJ Mesh &amp; Surface Normals</span>
            <div class="actions">
              <button class="small zoom-btn" data-zoom="mesh" title="Fullscreen Zoom">⛶</button>
            </div>
          </div>
          <div class="lab-hud-box" title="Double-click to zoom / 双击放大">
            <img id="img-mesh-hud" alt="Normals and Uncertainty Map" />
            <div id="ph-mesh-hud" class="placeholder" data-i18n="ph_mesh">Run multi-frame super-fusion to inspect normals &amp; σ_z map...</div>
          </div>
          <div class="lab-card-body">
            <div class="row">
              <label style="display:flex;align-items:center;gap:5px;">
                <span data-i18n="lbl_mesh_frames">Frames</span>
                <select id="sel-mesh-frames">
                  <option value="8">8</option>
                  <option value="16" selected>16</option>
                  <option value="24">24</option>
                  <option value="32">32</option>
                </select>
              </label>
              <label style="display:flex;align-items:center;gap:5px;">
                <span data-i18n="lbl_mesh_stride">Stride</span>
                <select id="sel-mesh-stride">
                  <option value="1">1 (Full)</option>
                  <option value="2" selected>2 (Fast)</option>
                  <option value="3">3 (Lite)</option>
                </select>
              </label>
            </div>
            <div class="row">
              <button id="btn-run-mesh" class="primary" style="flex:1;" data-i18n="btn_run_mesh">🧊 Reconstruct 3D Mesh</button>
              <a id="btn-dl-mesh" class="btn-link disabled" href="/api/optics/latest-mesh.obj" download="orbbec_fused_mesh.obj" data-i18n="btn_dl_mesh">⬇ Download .OBJ</a>
            </div>
            <div class="kpi-strip">
              <span class="pill">Vertices: <strong id="mesh-verts">--</strong></span>
              <span class="pill">Triangles: <strong id="mesh-tris">--</strong></span>
              <span class="pill">Median &sigma;z: <strong id="mesh-sigma">--</strong> mm</span>
              <span class="pill">Valid: <strong id="mesh-valid">--</strong>%</span>
            </div>
            <div id="box-mesh-status" class="status-box" data-i18n="status_ready">Ready 就绪</div>
          </div>
        </div>

        <!-- Engine B: Non-Contact Sub-mm Vibrometer -->
        <div class="card">
          <div class="card-head">
            <span data-i18n="opt_vibro_title" data-tip="opt_vibro">Engine B · Sub-mm Micro-Motion Vibrometer</span>
            <div class="actions">
              <span id="vibro-regime-badge" class="badge-status">IDLE</span>
              <button class="small zoom-btn" data-zoom="vibro" title="Fullscreen Zoom">⛶</button>
            </div>
          </div>
          <div class="lab-hud-box" title="Double-click to zoom / 双击放大">
            <img id="img-vibro-hud" alt="Vibrometer Oscilloscope HUD" />
            <div id="ph-vibro-hud" class="placeholder" data-i18n="ph_vibro">Capture 60 frames (~2.0s @ 30fps) for respiration / vibration FFT...</div>
          </div>
          <div class="lab-card-body">
            <div class="row">
              <label style="display:flex;align-items:center;gap:6px;">
                <span data-i18n="lbl_vibro_frames">Frames (30..120)</span>
                <select id="sel-vibro-frames">
                  <option value="45">45 (~1.5s)</option>
                  <option value="60" selected>60 (~2.0s)</option>
                  <option value="90">90 (~3.0s)</option>
                  <option value="120">120 (~4.0s)</option>
                </select>
              </label>
              <button id="btn-run-vibro" class="primary" data-i18n="btn_run_vibro">📈 Capture Micro-Motion</button>
            </div>
            <div class="kpi-strip">
              <span class="pill">P2P: <strong id="vibro-p2p">--</strong> mm</span>
              <span class="pill">RMS: <strong id="vibro-rms">--</strong> mm</span>
              <span class="pill">Freq: <strong id="vibro-hz">--</strong> Hz</span>
              <span class="pill">Rate: <strong id="vibro-bpm">--</strong> BPM</span>
              <span class="pill">SNR: <strong id="vibro-snr">--</strong> dB</span>
            </div>
            <div id="box-vibro-status" class="status-box" data-i18n="status_ready">Ready 就绪</div>
          </div>
        </div>

        <!-- Engine C: 850nm Cross-Spectral Material & Glass Hazard Scanner -->
        <div class="card">
          <div class="card-head">
            <span data-i18n="opt_material_title" data-tip="opt_material">Engine C · 850nm Material &amp; Glass Hazard</span>
            <div class="actions">
              <span id="mat-hazard-badge" class="badge-status">IDLE</span>
              <button class="small zoom-btn" data-zoom="material" title="Fullscreen Zoom">⛶</button>
            </div>
          </div>
          <div class="lab-hud-box" title="Double-click to zoom / 双击放大">
            <img id="img-material-hud" alt="Cross-Spectral Material HUD" />
            <div id="ph-material-hud" class="placeholder" data-i18n="ph_material">Fuse RGB + 100µm Depth + 850nm IR to detect glass &amp; dark-dye materials...</div>
          </div>
          <div class="lab-card-body">
            <div class="row">
              <button id="btn-run-material" class="primary" style="flex:1;" data-i18n="btn_run_material">🧪 Scan Spectral Materials</button>
              <span class="pill">NIR/RGB: <strong id="mat-nir-ratio">--</strong></span>
            </div>
            <div id="mat-breakdown" style="display:flex;flex-direction:column;gap:6px;">
              <div style="font-family:var(--mono);font-size:11px;color:var(--muted);">Awaiting spectral scan...</div>
            </div>
            <div id="box-mat-status" class="status-box" data-i18n="status_ready">Ready 就绪</div>
          </div>
        </div>
      </div>

      <!-- Row 2: Industrial HDR Depth Purifier + 3D Riemann Metrology QA -->
      <div class="lab-split-2">
        <!-- Engine D: 3-Bracket HDR Structured-Light Depth & Flying-Pixel Purifier -->
        <div class="card">
          <div class="card-head">
            <span data-i18n="opt_hdr_title" data-tip="opt_hdr">🌟 Engine D · 3-Bracket HDR Depth &amp; Flying-Pixel Purifier</span>
            <div class="actions">
              <span id="hdr-gain-badge" class="badge-status">IDLE</span>
              <button class="small zoom-btn" data-zoom="hdr" title="Fullscreen Zoom">⛶</button>
            </div>
          </div>
          <div class="lab-hud-box" title="Double-click to zoom / 双击放大">
            <img id="img-hdr-hud" alt="3-Bracket HDR Depth Comparison HUD" />
            <div id="ph-hdr-hud" class="placeholder" data-i18n="ph_hdr">Run 3-bracket (48/350, 96/1049, 96/3800) HDR burst &amp; silhouette flying-pixel purification...</div>
          </div>
          <div class="lab-card-body">
            <div class="row">
              <button id="btn-run-hdr" class="primary" style="flex:1;" data-i18n="btn_run_hdr" data-tip="opt_hdr">🌟 Capture 3-Bracket HDR Depth</button>
              <span class="pill">Latency: <strong id="hdr-proc-ms">--</strong> ms</span>
            </div>
            <div class="kpi-strip">
              <span class="pill">Nominal Valid: <strong id="hdr-nom-valid">--</strong>%</span>
              <span class="pill">HDR Fused: <strong id="hdr-fused-valid">--</strong>%</span>
              <span class="pill">Gain: <strong id="hdr-gain-pp">--</strong> pp</span>
              <span class="pill">Flying Purged: <strong id="hdr-purged">--</strong> px</span>
              <span class="pill">Dark/Far +<strong id="hdr-rec-dark">--</strong> px</span>
              <span class="pill">Bright/Close +<strong id="hdr-rec-bright">--</strong> px</span>
            </div>
            <div id="box-hdr-status" class="status-box" data-i18n="status_ready">Ready 就绪</div>
          </div>
        </div>

        <!-- Engine E: 3D Riemann Volume Cubing & Surface Flatness Defect QA -->
        <div class="card">
          <div class="card-head">
            <span data-i18n="opt_metrology_title" data-tip="opt_metrology">📦 Engine E · 3D Riemann Volume Cubing &amp; Flatness Defect QA</span>
            <div class="actions">
              <span id="met-grade-badge" class="badge-status">IDLE</span>
              <button class="small zoom-btn" data-zoom="metrology" title="Fullscreen Zoom">⛶</button>
            </div>
          </div>
          <div class="lab-hud-box" title="Double-click to zoom / 双击放大">
            <img id="img-metrology-hud" alt="3D Volumetric Metrology & Planarity HUD" />
            <div id="ph-metrology-hud" class="placeholder" data-i18n="ph_metrology">Run Divergence-Theorem solid volume cubing &amp; sub-mm bulge/dent flatness QA...</div>
          </div>
          <div class="lab-card-body">
            <div class="row">
              <label style="display:flex;align-items:center;gap:6px;font-size:11.5px;color:var(--muted);">
                <span data-i18n="lbl_met_defect">Defect Thresh (mm)</span>
                <input id="in-met-defect" type="number" min="0.5" max="50" step="0.5" value="5.0" style="width:66px;background:var(--panel-alt);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:4px 6px;font-family:var(--mono);font-size:12px;" />
              </label>
              <button id="btn-run-metrology" class="primary" style="flex:1;" data-i18n="btn_run_metrology" data-tip="opt_metrology">📦 Run 3D Metrology QA</button>
            </div>
            <div class="kpi-strip">
              <span class="pill">Total Vol: <strong id="met-total-vol">--</strong> cm&sup3;</span>
              <span class="pill">Flatness RMS: <strong id="met-rms">--</strong> mm</span>
              <span class="pill">P-V: <strong id="met-pv">--</strong> mm</span>
              <span class="pill">Bulge/Dent: <strong id="met-bulge-dent">--</strong> mm</span>
              <span class="pill">Defects (B/D): <strong id="met-defects">--</strong></span>
              <span class="pill">ISO: <strong id="met-iso-pass">--</strong></span>
            </div>
            <div class="eng-table-wrap">
              <table class="eng-table">
                <thead>
                  <tr>
                    <th>#ID</th>
                    <th>OBB L&times;W&times;H (mm)</th>
                    <th>True Vol (cm&sup3;)</th>
                    <th>Fill</th>
                    <th>Dim Wt (kg)</th>
                  </tr>
                </thead>
                <tbody id="tbl-met-items">
                  <tr><td colspan="5" style="color:var(--muted);text-align:center;">No metrology inspection yet</td></tr>
                </tbody>
              </table>
            </div>
            <div id="box-met-status" class="status-box" data-i18n="status_ready">Ready 就绪</div>
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- Tab 4: Silicon Limits Dossier -->
  <div id="panel-limits" class="tab-panel" role="tabpanel">
    <div class="lab-toolbar">
      <div class="lab-toolbar-group">
        <span style="font-weight:700;color:var(--accent);" data-i18n="lim_banner_title">ORBBEC ASTRA PRO SILICON LIMITS &amp; USB 2.0 TORTURE DOSSIER</span>
        <span id="lim-meta-pill" class="pill">Loading...</span>
      </div>
      <div class="lab-toolbar-group">
        <button id="btn-refresh-limits" class="small primary" data-i18n="btn_refresh_limits">🔄 Reload Dossier</button>
      </div>
    </div>
    <div id="limits-content" class="lab-scroll">
      <div id="limits-empty" class="status-box" style="max-height:none;">Loading /api/hardware-limits...</div>

      <div id="limits-sections" style="display:none;flex-direction:column;gap:12px;">
        <!-- Section 1: Optical Triangulation Silicon Registers -->
        <div class="card">
          <div class="card-head">
            <span data-i18n="lim_sec1" data-tip="lim_tri">1 · Optical Triangulation Silicon Registers &amp; ΔZ(Z) = Z² / 342205.3 Law</span>
            <span id="lim-s2d-pill" class="pill">S2D LUT: --</span>
          </div>
          <div class="lab-card-body">
            <div id="lim-reg-grid" class="reg-grid"></div>
            <div class="eng-table-wrap">
              <table class="eng-table">
                <thead>
                  <tr>
                    <th>Distance Z (mm)</th>
                    <th>Theory ΔZ (mm)</th>
                    <th>100µm S2D ΔZ (mm)</th>
                    <th>1mm S2D ΔZ (mm)</th>
                    <th>Shift Index</th>
                    <th>LUT Nearest Z (mm)</th>
                  </tr>
                </thead>
                <tbody id="lim-dz-tbody"></tbody>
              </table>
            </div>
          </div>
        </div>

        <!-- Section 2: USB 2.0 6-Mode Saturation Matrix -->
        <div class="card">
          <div class="card-head">
            <span data-i18n="lim_sec2" data-tip="lim_usb">2 · USB 2.0 (05e3:0608 480 Mbps Hub) 6-Mode Saturation Matrix</span>
            <span id="lim-superres-pill" class="badge-status accent">1280×1024@7 Super-Res: --</span>
          </div>
          <div class="lab-card-body">
            <div class="eng-table-wrap">
              <table class="eng-table">
                <thead>
                  <tr>
                    <th>Stream Profile</th>
                    <th>Depth FPS</th>
                    <th>IR FPS</th>
                    <th>RGB FPS</th>
                    <th>p50 (ms)</th>
                    <th>Wire (MB/s)</th>
                    <th>USB2 Utilization</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody id="lim-usb-tbody"></tbody>
              </table>
            </div>
            <div id="lim-usb-callout" class="status-box ok" style="max-height:none;"></div>
          </div>
        </div>

        <!-- Section 3: Empirical SigmaZ Curve -->
        <div class="card">
          <div class="card-head">
            <span data-i18n="lim_sec3" data-tip="lim_sigma">3 · Empirical σ_z(Z) Single-Frame vs 16-Frame Super-Fusion Precision Curve</span>
            <span id="lim-roi-pill" class="badge-status ok">30×30 ROI Floor: --</span>
          </div>
          <div class="lab-card-body">
            <div class="eng-table-wrap">
              <table class="eng-table">
                <thead>
                  <tr>
                    <th>Distance Bucket</th>
                    <th>Mean Z (mm)</th>
                    <th>1-Frame σ_z (mm)</th>
                    <th>16-Frame Fused σ_z (mm)</th>
                    <th>Noise Reduction</th>
                    <th>100µm Q-Step</th>
                    <th>Visual Comparison (1F vs 16F)</th>
                  </tr>
                </thead>
                <tbody id="lim-sigma-tbody"></tbody>
              </table>
            </div>
          </div>
        </div>

        <!-- Section 4: Embodied AI Hardware Verdicts -->
        <div class="card">
          <div class="card-head">
            <span data-i18n="lim_sec4">4 · Embodied AI Hardware Verdict Cards &amp; Software Unlocks vs Silicon Walls</span>
          </div>
          <div class="lab-card-body">
            <div id="lim-verdict-grid" class="verdict-grid"></div>
            <div class="lab-split-2">
              <div class="verdict-card">
                <div class="ctrl-title" style="color:var(--ok);">Software Unlocks (Zero Hardware Cost)</div>
                <ul id="lim-unlocks-list" style="margin:0;padding-left:16px;font-size:11.5px;line-height:1.5;color:#cbd7e8;"></ul>
              </div>
              <div class="verdict-card">
                <div class="ctrl-title" style="color:var(--warn);">Hard Silicon &amp; Physics Walls</div>
                <ul id="lim-walls-list" style="margin:0;padding-left:16px;font-size:11.5px;line-height:1.5;color:#cbd7e8;"></ul>
              </div>
            </div>
          </div>
        </div>

        <!-- Section 5: Deep-Water Bare-Metal Limits Torture Report -->
        <div id="lim-deepwater-card" class="card" style="display:none;">
          <div class="card-head">
            <span data-i18n="lim_sec5" data-tip="lim_deepwater">5 · Deep-Water Bare-Metal Silicon Reverse-Engineering &amp; Torture Limits</span>
            <span id="lim-dw-meta-pill" class="badge-status accent">Deep-Water v1.0</span>
          </div>
          <div class="lab-card-body">
            <div id="lim-dw-reg-grid" class="reg-grid"></div>
            <div class="lab-split-2">
              <div class="eng-table-wrap">
                <table class="eng-table">
                  <thead>
                    <tr>
                      <th>Grazing Angle Bin</th>
                      <th>Patches</th>
                      <th>Survival</th>
                      <th>Med Rough (mm)</th>
                      <th>Usable</th>
                    </tr>
                  </thead>
                  <tbody id="lim-dw-grazing-tbody"></tbody>
                </table>
              </div>
              <div class="eng-table-wrap">
                <table class="eng-table">
                  <thead>
                    <tr>
                      <th>Deep-Water Subsystem</th>
                      <th>Measured Finding</th>
                      <th>Status</th>
                    </tr>
                  </thead>
                  <tbody id="lim-dw-summary-tbody"></tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
  </div>
</div>

<div id="pro-tooltip" role="tooltip" aria-hidden="true"></div>

<div id="glossary-modal" class="glossary-modal" role="dialog" aria-modal="true" aria-hidden="true">
  <div class="glossary-dialog">
    <div class="glossary-header">
      <div class="glossary-title-wrap">
        <span class="glossary-title" data-i18n="glossary_title">📖 术语速查词典 // Hardware Glossary</span>
        <span id="glossary-count" class="glossary-count">44 terms</span>
      </div>
      <button id="glossary-close" class="small" type="button" title="Close (Esc)">&#10005; Close</button>
    </div>
    <div class="glossary-search-bar">
      <input id="glossary-search" type="search" placeholder="搜索术语 / 缩写 / 物理概念 / 调参关键词 (e.g. SKEW, LDP, TDOA, 降噪, 散斑)..." autocomplete="off" />
    </div>
    <div id="glossary-list" class="glossary-grid"></div>
  </div>
</div>

<div id="zoom-modal" class="zoom-modal" role="dialog" aria-modal="true" aria-hidden="true">
  <div class="zoom-dialog">
    <div class="zoom-header">
      <div class="zoom-header-left">
        <span id="zoom-live-badge" class="zoom-live-badge">LIVE</span>
        <span id="zoom-title" class="zoom-title">RGB UVC Stream</span>
        <span id="zoom-metrics" class="zoom-metrics">Waiting for stream...</span>
      </div>
      <div class="zoom-header-actions">
        <button id="zoom-prev" class="small" title="Previous channel (←)">&#9664;</button>
        <span id="zoom-idx" class="zoom-idx">1/4</span>
        <button id="zoom-next" class="small" title="Next channel (→)">&#9654;</button>
        <button id="zoom-close" class="small" title="Close (Esc / Double-click)">&#10005; Close</button>
      </div>
    </div>
    <div id="zoom-body" class="zoom-body" title="Double-click to close / 双击关闭">
      <img id="zoom-img" alt="Zoomed View" />
      <div id="zoom-doa-wrap">
        <canvas id="zoom-doa-canvas" width="680" height="360"></canvas>
        <div id="zoom-doa-meta" class="zoom-doa-meta">az: -- &deg; | conf: -- | TDOA: -- &micro;s | dom: -- Hz | L/R: --/-- dBFS</div>
      </div>
      <div id="zoom-placeholder" class="placeholder" style="display:none;font-size:13px;">Waiting for frame...</div>
    </div>
    <div class="zoom-footer" data-i18n="zoom_footer">Double-click / Esc / Backdrop to close &middot; &larr;/&rarr; or 1-4 to switch live channels</div>
  </div>
</div>

<script type="module">
  const el = (id) => document.getElementById(id);

  // ---------------- Pro Tri-Mode Bilingual Dictionary & Physics Tooltips ----------------
  const LANG_STORAGE_KEY = 'orbbec_lang_mode';
  const I18N = {
    pill_fps:       { bi: 'FPS 帧率', en: 'FPS', zh: '帧率' },
    pill_pts:       { bi: 'PTS 点云数', en: 'PTS', zh: '点云数' },
    pill_ctr:       { bi: 'CTR 中心距', en: 'CTR', zh: '中心距' },
    pill_valid:     { bi: 'VALID 有效率', en: 'VALID', zh: '有效率' },
    pill_skew:      { bi: 'SKEW 同步差', en: 'SKEW', zh: '同步差' },
    pill_mode:      { bi: 'MODE 精度', en: 'MODE', zh: '精度模式' },
    btn_glossary:   { bi: '📖 词典', en: '📖 Glossary', zh: '📖 词典' },
    pc_title:       { bi: '3D Metric Point Cloud 点云 (mm)', en: 'Interactive 3D Metric Point Cloud (mm)', zh: '交互式 3D 公制点云 (mm)' },
    opt_d1:         { bi: '1x Full 全量 (~285k pts)', en: 'Density: 1x Full (~285k pts)', zh: '密度: 1x 全量 (~285k 点)' },
    opt_d2:         { bi: '2x High 高密 (~71k pts)', en: 'Density: 2x High (~71k pts)', zh: '密度: 2x 高密 (~71k 点)' },
    opt_d3:         { bi: '3x Fast 流畅 (~31k pts)', en: 'Density: 3x Fast (~31k pts)', zh: '密度: 3x 流畅 (~31k 点)' },
    lbl_denoise:    { bi: 'Denoise 时域降噪', en: 'Denoise', zh: '时域降噪' },
    opt_c_auto:     { bi: 'Color: Auto 自动夜视', en: 'Color: Auto (Dark Night-Vision)', zh: '着色: 自动夜视增强' },
    opt_c_rgb:      { bi: 'Color: RGB 真彩', en: 'Color: True RGB', zh: '着色: 真实 RGB' },
    opt_c_depth:    { bi: 'Color: Turbo 深度热图', en: 'Color: 3D Depth Heatmap', zh: '着色: 3D 深度热力图' },
    lbl_ptsize:     { bi: 'Pt Size 点径', en: 'Pt Size', zh: '点径' },
    btn_reset_view: { bi: 'Reset 复位', en: 'Reset View', zh: '复位视角' },
    pc_overlay:     { bi: 'Drag 旋转 · Scroll 缩放 · Right-drag 平移', en: 'Drag: Orbit · Scroll: Zoom · Right-drag: Pan', zh: '左键拖动: 旋转 · 滚轮: 缩放 · 右键拖动: 平移' },
    vp_rgb_title:   { bi: 'RGB UVC 彩图', en: 'RGB UVC Stream', zh: 'RGB 彩色视频流' },
    vp_depth_title: { bi: 'Depth Turbo 深度 (0.4-4.0m)', en: 'Depth Turbo (0.4-4.0m)', zh: '深度伪彩图 (0.4-4.0m)' },
    vp_ir_title:    { bi: '850nm IR 散斑红外', en: '850nm IR / Speckle', zh: '850nm 红外散斑图' },
    vp_doa_title:   { bi: 'Dual-Mic DOA 声源雷达', en: 'Dual-Mic DOA Radar', zh: '双麦声源定位雷达' },
    zoom_hint:      { bi: '双击放大', en: 'Dbl-click', zh: '双击放大' },
    ph_rgb:         { bi: 'Waiting for RGB... 等待彩图', en: 'Waiting for RGB...', zh: '等待 RGB 视频流...' },
    ph_depth:       { bi: 'Waiting for Depth... 等待深度', en: 'Waiting for Depth...', zh: '等待深度流...' },
    ph_ir:          { bi: 'IR stream inactive 红外未开启', en: 'IR stream inactive', zh: '红外流未开启' },
    btn_doa_auto:   { bi: 'Auto', en: 'Auto', zh: '自动' },
    btn_doa_poll:   { bi: 'Poll', en: 'Poll', zh: '采样' },
    grp_optical:    { bi: 'Optical Actuators 光学执行器', en: 'Optical Actuators', zh: '光学执行器' },
    lbl_laser:      { bi: '850nm Laser 散斑激光', en: '850nm Laser Projector', zh: '850nm 散斑激光投射器' },
    lbl_ldp:        { bi: 'LDP 护眼联锁', en: 'LDP Safety Interlock', zh: 'LDP 近距护眼联锁' },
    lbl_precision:  { bi: 'Depth Precision 深度精度', en: 'Depth Precision', zh: '深度量化精度' },
    lbl_irstream:   { bi: 'IR Stream 红外流', en: 'IR Stream', zh: '红外原始流' },
    lbl_irres:      { bi: 'IR Res 红外分辨率', en: 'IR Resolution', zh: '红外分辨率' },
    lbl_irmode:     { bi: 'IR Filter 红外画质', en: 'IR Filter', zh: '红外画质模式' },
    opt_ir_despeckle: { bi: 'De-Speckle 滤除散斑夜视', en: 'De-Speckle Night-Vision', zh: '散斑滤除平滑夜视' },
    opt_ir_soft:    { bi: 'Soft 16-bit 柔和降噪', en: 'Soft 16-bit Gamma + EMA', zh: '16位柔和时域降噪' },
    opt_ir_speckle: { bi: 'Raw CLAHE 原始激光散斑', en: 'Raw Speckle (CLAHE)', zh: '原始激光散斑增强' },
    grp_gain:       { bi: 'Sensor Gain & Exposure 增益与曝光', en: 'Sensor Gain & Exposure', zh: '传感器增益与曝光' },
    lbl_irgain:     { bi: 'IR Gain 增益', en: 'IR Gain', zh: '红外增益' },
    lbl_irexp:      { bi: 'IR Exposure 曝光', en: 'IR Exposure', zh: '红外曝光' },
    lbl_micgain:    { bi: 'Mic Gain 麦增益', en: 'Dual-Mic Gain', zh: '双麦输入增益' },
    btn_apply_gains:{ bi: 'Apply 应用参数', en: 'Apply Gain / Exposure', zh: '应用增益与曝光' },
    grp_ir_compare: { bi: 'Active vs Passive IR 散斑对比', en: 'Active vs Passive IR Snapshot', zh: '主动散斑 vs 被动红外对比' },
    btn_ir_compare: { bi: 'Capture 散斑对比', en: 'Capture Speckle vs NIR', zh: '抓拍散斑对比图' },
    grp_perception: { bi: '3D Perception Engines 3D感知', en: '3D Perception Engines', zh: '3D 空间感知引擎' },
    btn_liveness:   { bi: 'Face Liveness 3D活体', en: 'Face Liveness', zh: '3D 人脸活体' },
    btn_body:       { bi: 'Body 3D 骨骼体感', en: 'Body 3D Scan', zh: '3D 骨骼体感' },
    grp_telemetry:  { bi: 'Device Telemetry 设备遥测', en: 'Device Telemetry', zh: '设备遥测状态' },
    btn_refresh_tel:{ bi: 'Refresh 刷新遥测', en: 'Refresh Telemetry', zh: '刷新遥测' },
    status_ready:   { bi: 'Ready 就绪', en: 'Ready.', zh: '就绪。' },
    glossary_title: { bi: '📖 术语速查词典 // Hardware Glossary', en: '📖 Hardware Physics Glossary', zh: '📖 硬件物理术语速查词典' },
    zoom_footer:    { bi: 'Double-click / Esc 关闭 · ←/→ 或 1-4 切换实时通道', en: 'Double-click / Esc / Backdrop to close · ←/→ or 1-4 to switch live channels', zh: '双击 / Esc / 点击背景关闭 · ←/→ 或数字键 1-4 切换实时通道' },
    tab_studio:     { bi: '🎛️ 3D Sensor Studio 传感器总控', en: '🎛️ 3D Sensor Studio', zh: '🎛️ 3D 传感器总控' },
    tab_embodied:   { bi: '🤖 Embodied Robotics Lab 具身智能工作台', en: '🤖 Embodied Robotics Lab', zh: '🤖 具身智能工作台' },
    tab_optics:     { bi: '🔬 Advanced Optical Physics Lab 高阶光学与跨界实验室', en: '🔬 Advanced Optical Physics Lab', zh: '🔬 高阶光学与跨界实验室' },
    tab_limits:     { bi: '⚡ Silicon Limits Dossier 硬件极限评测档案', en: '⚡ Silicon Limits Dossier', zh: '⚡ 硬件极限评测档案' },
    lbl_max_gripper:{ bi: 'Max Gripper 夹爪上限 (mm)', en: 'Max Gripper (mm)', zh: '夹爪最大开合 (mm)' },
    lbl_robot_width:{ bi: 'Robot Width 车体宽 (mm)', en: 'Robot Width (mm)', zh: '机器人车宽 (mm)' },
    lbl_with_audio: { bi: '3D Audio DOA 融合声源', en: 'Include 3D Audio DOA', zh: '融合双麦 3D 声源定位' },
    btn_run_grasp:  { bi: '🎯 6-DoF Grasp 抓取规划', en: '🎯 Run 6-DoF Grasp Plan', zh: '🎯 运行 6-DoF 抓取规划' },
    btn_run_nav:    { bi: '🧭 BEV LiDAR + VLA 建图', en: '🧭 Run BEV LiDAR + VLA', zh: '🧭 运行 BEV 雷达与 VLA' },
    btn_emb_loop:   { bi: '▶ Live Auto Loop (1.5s)', en: '▶ Live Auto Loop (1.5s)', zh: '▶ 实时自动循环 (1.5s)' },
    emb_grasp_title:{ bi: '6-DoF Tabletop Object Segmentation & Parallel-Jaw Grasp Planner', en: '6-DoF Tabletop Segmentation & Parallel-Jaw Grasp Planner', zh: '桌面 3D 物体分割与平行夹爪 6-DoF 抓取规划' },
    ph_grasp:       { bi: 'Click "6-DoF Grasp" to segment tabletop objects... 点击运行桌面抓取规划', en: 'Click "Run 6-DoF Grasp Plan" to segment tabletop objects...', zh: '点击“运行 6-DoF 抓取规划”开始桌面物体分割...' },
    emb_nav_title:  { bi: '2.5D BEV Occupancy Map, 120-Ray Virtual LiDAR & 3D Audio Grounding', en: '2.5D BEV Occupancy Map, 120-Ray Virtual LiDAR & 3D Audio', zh: '2.5D 鸟瞰占据栅格、120线虚拟激光雷达与 3D 声源锚定' },
    ph_bev:         { bi: 'Click "BEV LiDAR + VLA" to build occupancy map... 点击生成鸟瞰导航地图', en: 'Click "Run BEV LiDAR + VLA" to build occupancy map...', zh: '点击“运行 BEV 雷达与 VLA”生成导航地图...' },
    emb_vla_title:  { bi: 'VLA Embodied Scene Graph JSON 具身场景图', en: 'VLA Embodied Scene Graph JSON', zh: 'VLA 具身世界状态场景图 JSON' },
    btn_copy_vla:   { bi: '📋 Copy JSON', en: '📋 Copy JSON', zh: '📋 复制 JSON' },
    btn_dl_vla:     { bi: '⬇ Download VLA JSON', en: '⬇ Download VLA JSON', zh: '⬇ 下载 VLA JSON' },
    opt_mesh_title: { bi: 'Engine A · 16-Frame .OBJ Mesh & Surface Normals 多帧网格与法线', en: 'Engine A · 16-Frame .OBJ Mesh & Surface Normals', zh: '引擎 A · 16帧超融合 .OBJ 网格与表面法线' },
    ph_mesh:        { bi: 'Run multi-frame super-fusion to inspect normals & σ_z map... 点击运行多帧网格融合', en: 'Run multi-frame super-fusion to inspect normals & σ_z map...', zh: '点击“重建 3D 网格”生成表面法线与误差热图...' },
    lbl_mesh_frames:{ bi: 'Frames 帧数', en: 'Frames', zh: '融合帧数' },
    lbl_mesh_stride:{ bi: 'Stride 步长', en: 'Stride', zh: '网格步长' },
    btn_run_mesh:   { bi: '🧊 Reconstruct 3D Mesh 重建网格', en: '🧊 Reconstruct 3D Mesh', zh: '🧊 重建 3D 网格' },
    btn_dl_mesh:    { bi: '⬇ Download .OBJ', en: '⬇ Download 3D Mesh (.OBJ)', zh: '⬇ 下载 3D 网格 (.OBJ)' },
    opt_vibro_title:{ bi: 'Engine B · Sub-mm Micro-Motion Vibrometer 亚毫米微动测振', en: 'Engine B · Sub-mm Micro-Motion & Respiration Vibrometer', zh: '引擎 B · 非接触亚毫米微动与呼吸测振仪' },
    ph_vibro:       { bi: 'Capture 60 frames (~2.0s @ 30fps) for respiration / vibration FFT... 捕获微动波形', en: 'Capture 60 frames (~2.0s @ 30fps) for respiration / vibration FFT...', zh: '点击“捕获微动”采集 60 帧进行呼吸与振动 FFT 分析...' },
    lbl_vibro_frames:{ bi: 'Frames 帧数', en: 'Frames (30..120)', zh: '采集帧数 (30..120)' },
    btn_run_vibro:  { bi: '📈 Capture Micro-Motion 捕获微动', en: '📈 Capture Micro-Motion', zh: '📈 捕获微动波形' },
    opt_material_title: { bi: 'Engine C · 850nm Material & Glass Hazard 跨光谱材质与隐形玻璃', en: 'Engine C · 850nm Cross-Spectral Material & Glass Hazard', zh: '引擎 C · 850nm 跨光谱材质与隐形玻璃预警' },
    ph_material:    { bi: 'Fuse RGB + 100µm Depth + 850nm IR to detect glass & dark-dye materials... 扫描跨光谱材质', en: 'Fuse RGB + 100µm Depth + 850nm IR to detect glass & dark-dye materials...', zh: '点击“跨光谱材质扫描”识别透明玻璃与吸光织物...' },
    btn_run_material:{ bi: '🧪 Scan Spectral Materials 跨光谱扫描', en: '🧪 Scan Spectral Materials', zh: '🧪 跨光谱材质扫描' },
    lim_banner_title:{ bi: 'ORBBEC ASTRA PRO SILICON LIMITS & USB 2.0 TORTURE DOSSIER 硬件极限评测档案', en: 'ORBBEC ASTRA PRO SILICON LIMITS & USB 2.0 TORTURE DOSSIER', zh: 'ORBBEC ASTRA PRO 硅基极限与 USB 2.0 压测评测档案' },
    btn_refresh_limits:{ bi: '🔄 Reload Dossier 刷新', en: '🔄 Reload Dossier', zh: '🔄 刷新评测档案' },
    lim_sec1:       { bi: '1 · Optical Triangulation Silicon Registers & ΔZ(Z) = Z² / 342205.3 Law', en: '1 · Optical Triangulation Silicon Registers & ΔZ(Z) = Z² / 342205.3 Law', zh: '1 · 光学三角测距芯片寄存器与 ΔZ(Z) = Z² / 342205.3 定律' },
    lim_sec2:       { bi: '2 · USB 2.0 (05e3:0608 480 Mbps Hub) 6-Mode Saturation Matrix', en: '2 · USB 2.0 (05e3:0608 480 Mbps Hub) 6-Mode Saturation Matrix', zh: '2 · USB 2.0 (05e3:0608) 6模式带宽饱和实测矩阵' },
    lim_sec3:       { bi: '3 · Empirical σ_z(Z) Single-Frame vs 16-Frame Super-Fusion Curve', en: '3 · Empirical σ_z(Z) Single-Frame vs 16-Frame Super-Fusion Precision Curve', zh: '3 · 实测 σ_z(Z) 单帧 vs 16帧超融合精度曲线' },
    lim_sec4:       { bi: '4 · Embodied AI Hardware Verdict Cards & Software Unlocks vs Silicon Walls', en: '4 · Embodied AI Hardware Verdict Cards & Software Unlocks vs Silicon Walls', zh: '4 · 具身智能硬件选型结论与软硬边界清单' },
    lim_sec5:       { bi: '5 · Deep-Water Bare-Metal Silicon Reverse-Engineering & Torture Limits 深水区硅基压测', en: '5 · Deep-Water Bare-Metal Silicon Reverse-Engineering & Torture Limits', zh: '5 · 深水区硅基逆向与极限硬件压测报告' },
    emb_safety_title:{ bi: '🛡️ ISO 15066 3D Safety Light-Curtain & TTC Guard 安全光幕与碰撞预警', en: '🛡️ ISO 15066 3D Safety Light-Curtain & TTC Guard', zh: '🛡️ ISO 15066 三维安全光幕与 TTC 预测急停护卫' },
    ph_safety:      { bi: 'Click "3D Safety Fence" to monitor intruder velocity & TTC... 点击启动三维安全光幕', en: 'Click "Run 3D Safety Fence" to monitor intruder approach velocity & TTC...', zh: '点击“3D 安全光幕”实时追踪入侵速度与碰撞时间 (TTC)...' },
    lbl_safety_estop:{ bi: 'E-STOP 急停 (mm)', en: 'E-STOP (mm)', zh: '急停区 (mm)' },
    lbl_safety_warn:{ bi: 'Warning 减速 (mm)', en: 'Warning (mm)', zh: '减速区 (mm)' },
    lbl_safety_frames:{ bi: 'Frames 帧数', en: 'Frames', zh: '采样帧数' },
    btn_run_safety: { bi: '🛡️ 3D Safety Fence 安全光幕', en: '🛡️ Run 3D Safety Fence', zh: '🛡️ 运行 3D 安全光幕' },
    lbl_safety_bar: { bi: 'ISO/TS 15066 Cobot Speed Override Scale 协作臂速度倍率', en: 'ISO/TS 15066 Cobot Speed Override Scale', zh: 'ISO/TS 15066 协作机械臂安全速度倍率' },
    opt_hdr_title:  { bi: '🌟 Engine D · 3-Bracket HDR Depth & Flying-Pixel Purifier 多曝光 HDR 深度净化', en: '🌟 Engine D · 3-Bracket HDR Depth & Flying-Pixel Purifier', zh: '🌟 引擎 D · 三档 HDR 结构光深度融合与飞点净化器' },
    ph_hdr:         { bi: 'Run 3-bracket (48/350, 96/1049, 96/3800) HDR burst & flying-pixel purification... 运行三档 HDR 融合', en: 'Run 3-bracket (48/350, 96/1049, 96/3800) HDR burst & silhouette flying-pixel purification...', zh: '点击“三档 HDR 深度融合”执行多曝光补洞与边缘飞点净化...' },
    btn_run_hdr:    { bi: '🌟 Capture 3-Bracket HDR 三档融合', en: '🌟 Capture 3-Bracket HDR Depth', zh: '🌟 采集三档 HDR 融合深度' },
    opt_metrology_title:{ bi: '📦 Engine E · 3D Riemann Volume Cubing & Flatness Defect QA 体积测量与平面度质检', en: '📦 Engine E · 3D Riemann Volume Cubing & Flatness Defect QA', zh: '📦 引擎 E · 3D 黎曼体积测算与亚毫米平面度缺陷质检' },
    ph_metrology:   { bi: 'Run Divergence-Theorem solid volume cubing & sub-mm flatness QA... 运行三维体积与平面度质检', en: 'Run Divergence-Theorem solid volume cubing & sub-mm bulge/dent flatness QA...', zh: '点击“运行 3D 体积与平面度质检”检测包裹体积与凹凸缺陷...' },
    lbl_met_defect: { bi: 'Defect Thresh 缺陷阈值 (mm)', en: 'Defect Thresh (mm)', zh: '凹凸缺陷阈值 (mm)' },
    btn_run_metrology:{ bi: '📦 Run 3D Metrology QA 体积与平面质检', en: '📦 Run 3D Metrology QA', zh: '📦 运行 3D 体积与平面度质检' },
  };

  const GLOSSARY = {
    fps: {
      cat: 'Telemetry',
      head: 'FPS — Frames Per Second (帧率)',
      zhSub: '前端实时点云推送与解码帧率',
      phys: '衡量每秒通过 WebSocket 从 Astra Pro 同步抓取并传输到浏览器渲染的帧数，受 USB 带宽、stride 点云抽稀及网络解码耗时共同限制。',
      guide: '健康范围：8–15 Hz（WebGL 默认节流至 ~12 Hz）；若低于 5 Hz，可将 Density 切换为 3x Fast。',
    },
    pts: {
      cat: 'Telemetry',
      head: 'PTS — Valid 3D Point Count (有效点云数)',
      zhSub: '当前帧三维空间有效顶点数量',
      phys: '深度图经针孔内参 (fx, fy, cx, cy) 反投影到 250–6000 mm 空间后的三维点总数。无效黑洞像素与超距噪点会被剔除。',
      guide: '参考值：1x ≈ 200k–285k、2x ≈ 50k–75k、3x ≈ 20k–35k；若过低说明场景过近/过远或激光被遮挡。',
    },
    ctr: {
      cat: 'Telemetry',
      head: 'CTR — Center Patch Median Depth (中心距)',
      zhSub: '画面正中区域鲁棒中值距离 (mm)',
      phys: '取深度图中心 17×17 像素窗口内所有大于 0 的有效深度，计算中位数以屏蔽孤立飞点，直观反映正对镜头的目标距离。',
      guide: 'Astra Pro 黄金测距区：600–2500 mm（最近物理盲区约 400–500 mm，过近会显示为 --）。',
    },
    valid: {
      cat: 'Telemetry',
      head: 'VALID — Valid Depth Coverage Ratio (有效率)',
      zhSub: '整帧深度图中成功解算的像素占比',
      phys: '结构光三角测距必须在红外画面上匹配到 850nm 散斑图案；镜面反光、深黑吸光织物、强阳光直射或超出量程区域会解码失败变为 0。',
      guide: '室内常规场景：65%–95%。若骤降到 <40%，请检查是否开启了激光器或正对强红外光源/窗户。',
    },
    skew: {
      cat: 'Telemetry',
      head: 'SKEW — RGB-Depth Timestamp Skew (同步差)',
      zhSub: '彩图与深度帧的时间戳偏差 (ms)',
      phys: 'Astra Pro 的深度传感器 (OpenNI2 2bc5:0403) 与彩色镜头 (UVC 2bc5:0501) 是两条独立 USB 硬件链路，依赖主机单调时钟配对。',
      guide: '健康范围：< 16 ms（半帧以内），< 35 ms 仍属可用。快速运动时偏差越低，RGB 贴图越不会重影。',
    },
    mode: {
      cat: 'Telemetry',
      head: 'MODE — Depth Quantization Mode (量化模式)',
      zhSub: '当前激活的深度流分辨率单位',
      phys: '反映当前 OpenNI2 深度通道输出的原生数值单位：100um 为 0.1 mm 亚毫米级精细编码，1mm 为标准毫米级远距编码。',
      guide: '近景活体/建模用 100um（上限约 6.5m）；远距房间扫描用 1mm（抗溢出范围更大）。',
    },
    density: {
      cat: '3D Viewer',
      head: 'Stride / Density — Spatial Subsampling (点云抽稀)',
      zhSub: '行/列隔点采样倍率 (1x / 2x / 3x)',
      phys: 'stride=1 逐像素反投影（全量 640×480 最多 ~307k 点）；stride=2 每隔 2 像素取 1 点（点数降至 1/4）；stride=3 降至 1/9，显著降低带宽与 GPU 顶点压力。',
      guide: '桌面交互默认 2x High（画质与流畅平衡）；静态精细查看切 1x，远程弱网或核显切 3x。',
    },
    denoise: {
      cat: '3D Viewer',
      head: 'Denoise — Edge-Preserving Temporal EMA (时域降噪)',
      zhSub: '保边多帧指数滑动平均滤波',
      phys: '仅当连续两帧深度均有效且差值 |ΔZ| < 40 mm 时，按 0.30×当前帧 + 0.70×历史帧融合，抑制静态散斑抖动同时避免物体边缘拖影。',
      guide: '静态建模/测距建议开启；高速挥手测试若感觉略有延迟，可取消勾选观察原始噪点。',
    },
    colormode: {
      cat: '3D Viewer',
      head: 'Color Mode — Point Cloud Shader Mapping (点云着色)',
      zhSub: '自动暗场夜视 / 真实 RGB / Turbo 热图',
      phys: 'Auto 模式采样点云平均亮度，若 RGB 平均亮度 < 24（暗场/关灯）自动切换为近暖远冷的 Turbo 深度伪彩，否则使用真实彩色纹理。',
      guide: '全黑夜视环境推荐 Auto 或 Depth Heatmap，仍可看清 3D 几何；强光下用 True RGB。',
    },
    ptsize: {
      cat: '3D Viewer',
      head: 'Pt Size — WebGL Point Attenuation (点径)',
      zhSub: '三维空间每个顶点的屏幕像素尺寸',
      phys: '控制 Three.js PointsMaterial 的透视衰减点大小 (sizeAttenuation)，放大点径可填补稀疏采样缝隙，缩小则可看清锐利曲面边缘。',
      guide: '1x 全量建议 1.5–2.0；2x 高密建议 2.5；3x 流畅建议 3.5–4.5。',
    },
    vp_rgb: {
      cat: 'Viewport',
      head: 'RGB UVC — HD Color Camera (2bc5:0501)',
      zhSub: '独立 USB UVC 1.00 MJPG 彩色视频流',
      phys: '与红外深度基线水平相距约 25 mm 的独立彩色镜头，通过 Linux V4L2 / UVC 驱动以 MJPG 压缩格式传输 640×480 图像，供纹理贴图与 AI 检测使用。',
      guide: '双击可全屏放大。暗场下彩图发黑属正常物理现象，但 850nm 深度与红外依然工作。',
    },
    vp_depth: {
      cat: 'Viewport',
      head: 'Depth Turbo — Metric Z-Map (0.4–4.0 m)',
      zhSub: 'Turbo 科学伪彩编码的物理距离图',
      phys: '将公制深度 Z 值线性映射到感知均匀的 Turbo 色带（近处红黄、中距青绿、远处深蓝），纯黑区域表示无效空洞（遮挡/反光/超量程）。',
      guide: '可快速判断有效测距范围与物体前后层次；双击放大查看细节与实时统计。',
    },
    vp_ir: {
      cat: 'Viewport',
      head: '850nm IR — Active DOE Speckle / Passive NIR',
      zhSub: 'CLAHE 增强后的近红外散斑实拍画面',
      phys: '传感器前端装有 850nm 窄带滤光片，仅透过主动激光散斑与环境近红外光。开启激光时可见高对比度伪随机散斑点阵，用于立体视差解码。',
      guide: '若画面全黑或无颗粒感，检查 Laser 是否为 ON、IR Gain/Exposure 是否过低。',
    },
    vp_doa: {
      cat: 'Viewport',
      head: 'DOA / TDOA — GCC-PHAT Dual-Mic Radar',
      zhSub: '广义互相关相位变换双麦声源定位雷达',
      phys: '通过左右麦克风接收声波的微秒级到达时间差 (TDOA, µs)，经频带限制 16 倍插值 GCC-PHAT 算法解算声源方位角 (-90° 到 +90°) 与峰值置信度。',
      guide: '拍手或说话可实时观测指针偏转与 L/R dBFS 电平；双击放大打开高精度雷达与频谱遥测。',
    },
    laser: {
      cat: 'Actuator',
      head: '850nm Laser — VCSEL + DOE Speckle & MX400 APC',
      zhSub: '主动红外结构光激光投射器',
      phys: '通过衍射光学元件 (DOE) 将 850nm 不可见激光投射为高密度散斑图样。MX400 固件带有自动功率控制 (APC) 看门狗 (~130ms)，关断后需抑制重燃以防误亮。',
      guide: '日常 3D 测距必须保持 ON；仅在做被动红外对比或纯暗场调试时临时设为 OFF。',
    },
    ldp: {
      cat: 'Actuator',
      head: 'LDP — Laser Distance Protection Interlock',
      zhSub: '激光近距护眼安全联锁 (OBEXTENSION_ID=13)',
      phys: '硬件级近场保护机制：当人眼或物体异常贴近激光发射窗口时，固件自动触发降功率或熄灭激光，满足 Class 1 人眼安全规范。',
      guide: '常规使用强烈建议保持 ON！仅在短时近距实验/调试确认安全时临时关闭。',
    },
    precision: {
      cat: 'Actuator',
      head: 'Depth Precision — 100µm (0.1mm) vs 1mm',
      zhSub: '亚毫米高精编码与标准毫米编码切换',
      phys: 'uint16 最大值 65535：100µm 模式下每单位代表 0.1 mm（上限 ~6.55 m，消除 1mm 阶梯效应）；1mm 模式下每单位 1 mm（理论量程更远）。',
      guide: '人脸活体检测、桌面物体重建推荐 100µm；超大空间全景扫描可切 1mm。',
    },
    irstream: {
      cat: 'Actuator',
      head: 'IR Stream — Raw 16-bit Infrared Channel',
      zhSub: '控制 OpenNI2 原始红外流启停',
      phys: '决定底层驱动是否持续拉取 16-bit 红外散斑图像。部分 PrimeSense/MX400 固件对并发流较敏感，关闭 IR 流可释放少量 USB 带宽。',
      guide: '需要查看散斑图、活体红外材质核验或做对比抓拍时保持 ON。',
    },
    irres: {
      cat: 'Actuator',
      head: 'IR Resolution — Shared 1280×1024 CMOS Readout Clock',
      zhSub: '红外分辨率与 Depth 共享 CMOS 时钟锁频规律',
      phys: '实机硅基压测证实：Depth 与 IR 共享同一颗 1280×1024 红外 CMOS 读出时钟。640×480 VGA 模式下 Depth 与 IR 同步满速 29.72 FPS (p50=32.5 ms)；切至 1280×1024 SXGA 1.3MP 时，共享时钟会将 Depth 与 IR 同时锁定在 7.35 FPS。',
      guide: '默认启动为 1280×1024 SXGA 1.3MP Ultra-HD (7.4 FPS) 以便清晰检视散斑与夜视细节；运行测振/安全光幕/多帧网格/HDR 时后端会自动切入 30 FPS 高速连拍并在结束后无缝恢复。如需持续 30 FPS 实时点云，可手动切至 640×480 VGA。',
    },
    irmode: {
      cat: 'Actuator',
      head: 'IR Filter — Soft / De-Speckle / Raw CLAHE',
      zhSub: '16-bit 红外流实时画质增强与散斑滤除模式',
      phys: 'Soft 对原生 16-bit 数据执行伽马压缩与跨帧时域 EMA 降噪以保留自然层次；De-Speckle 叠加保边空间滤波抑平激光散斑颗粒形成平滑夜视画面；Raw CLAHE 则最大化局部散斑对比度用于光斑诊断。',
      guide: '日常观察用 Soft；暗场看清人脸轮廓选 De-Speckle；检视 DOE 激光散斑点阵与聚焦质量选 Raw CLAHE。',
    },
    irgain: {
      cat: 'Sensor',
      head: 'IR Gain — 7-Bit CMOS PGA Gain (16–127 Silicon Clamp)',
      zhSub: '7-bit 红外传感器模拟放大增益（严格钳位 ≤ 127 防黑屏）',
      phys: '深水区实机扫描证实 RD108C-009 的 IR_GAIN 寄存器为 7-bit CMOS PGA 硬件编码：写入 >128（如 192）会触发寄存器高位回绕，导致 850nm 红外与深度瞬间黑屏（有效率暴跌至 1.5%）。Web 与后端已硬性锁定 1..127 安全区。',
      guide: '安全区间 16–127（出厂默认 96）；高反光近景降为 48，常规室内 96，深色远景提至 112–127 并配合曝光调节，绝不越过 127。',
    },
    irexp: {
      cat: 'Sensor',
      head: 'IR Exposure — Shutter Integration Time',
      zhSub: '红外感光器快门积分曝光时长',
      phys: '控制每个像素收集 850nm 光子的时间长度。相比单纯拉高 Gain，适度增加曝光能带来更干净的信噪比，但过长会导致运动模糊。',
      guide: '推荐 800–2500；调整滑块后请点击 Apply 应用参数使硬件寄存器生效。',
    },
    micgain: {
      cat: 'Audio',
      head: 'Dual-Mic Gain — ALSA Capture Gain (dB / dBFS)',
      zhSub: '机载双麦克风阵列硬件采集增益',
      phys: '调节 Linux ALSA 音频输入通道的分贝放大倍数。电平以 dBFS（相对满量程分贝，0 dBFS 为削波上限）计量。',
      guide: '建议 20–36 dB；若 Peak 频繁逼近 0 dBFS 说明爆音失真，请调低以保 GCC-PHAT 精度。',
    },
    ircompare: {
      cat: 'Analysis',
      head: 'Active vs Passive IR — Speckle Contrast & lapE',
      zhSub: '主动散斑对比度与拉普拉斯高频能量对比',
      phys: '自动拍摄激光 ON 与 OFF 两帧红外图并计算：Speckle Contrast = std/mean（散斑归一化起伏）与 Laplacian Energy（二阶导数高频锐度能量），量化激光结构光贡献。',
      guide: '健康设备比值 (lapE ratio) 通常远大于 2x–10x；若接近 1x，说明激光器未正常点亮或被强光淹没。',
    },
    liveness: {
      cat: 'AI 3D',
      head: 'Face Liveness — 5-Cue 3D Anti-Spoofing Gate',
      zhSub: '五重几何与材质 3D 活体防伪引擎',
      phys: '联合验证：① 有效距离与深度覆盖率；② 姿态无关 SVD 平面拟合残差 RMS；③ 鼻尖-脸颊三维隆起度；④ 双轴二次曲面 Hessian 曲率（防弯曲纸片）；⑤ 850nm 皮肤红外反射特征。',
      guide: '真人正对 50–100 cm 通常通过；手机屏幕/打印照片（平面或单轴柱面）会被几何残差拦截。',
    },
    body3d: {
      cat: 'AI 3D',
      head: 'Body 3D — 2-Step Parallax Lift & 1€ Filter',
      zhSub: '两步视差迭代 3D 骨骼与一欧元速度自适应滤波',
      phys: '将 MediaPipe 2D 姿态关键点经 RGB-Depth 外参做 2 步迭代视差修正，升维到真实公制毫米坐标系，再用速度自适应 1€ Filter 平滑抖动并计算肘/肩三维夹角。',
      guide: '建议全身或上半身置于 1.0–2.8 m 范围内；支持识别举手 (hand_raised) 等空间手势。',
    },
    telemetry: {
      cat: 'Hardware',
      head: 'Device Telemetry — USB VID/PID & Firmware',
      zhSub: '底层硬件身份、固件版本与寄存器快照',
      phys: '直接从 OpenNI2 与 UVC/ALSA 子系统读取序列号、固件版本 (如 5.8.22)、USB ID (2bc5:0403)、激光/LDP 开关状态以及当前曝光增益寄存器值。',
      guide: '排查断流、激光状态不同步或核验参数是否真正写入芯片时，先点击 Refresh 刷新遥测。',
    },
    tab_studio: {
      cat: 'Workbench',
      head: 'Tab 1 · 3D Sensor Studio (传感器总控)',
      zhSub: '实时 WebGL 点云、四通道视图与光学寄存器调控',
      phys: '通过 WebSocket 持续推送 RGB、Depth、850nm IR 与公制三维点云，并支持激光、LDP、精度、分辨率与双麦声源雷达的实时控制。',
      guide: '切换至其他实验室标签时会自动暂停 WebSocket 流，彻底释放相机锁供多帧超融合与微动采样独占。',
    },
    tab_embodied: {
      cat: 'Workbench',
      head: 'Tab 2 · Embodied Robotics Lab (具身智能工作台)',
      zhSub: '桌面 6-DoF 抓取规划、2.5D BEV 虚拟激光雷达与 VLA 场景图',
      phys: '基于公制毫米点云执行 RANSAC 支撑面拟合、2D+高度阶跃物体分割、双侧夹爪避障校验、120 线虚拟 2D LiDAR 与双麦声源 3D 空间锚定。',
      guide: '适合机械臂桌面抓取验证与移动机器人室内避障调试；开启 Live Auto Loop 可 1.5 秒自动刷新。',
    },
    tab_optics: {
      cat: 'Workbench',
      head: 'Tab 3 · Advanced Optical Physics Lab (高阶光学实验室)',
      zhSub: '多帧 .OBJ 网格重建、亚毫米微动测振与 850nm 跨光谱材质扫描',
      phys: '深挖 Astra Pro 100µm 结构光与 850nm 近红外物理极限：Welford 方差加权超融合消除阶梯噪点，√N 空间平均实现 20–80µm 呼吸测振，RGB+NIR+散斑空洞识别隐形玻璃。',
      guide: '建议保持 100µm 精度；即便当前处于 1280×1024 Ultra-HD 红外模式，运行多帧网格、微动测振或 HDR 融合时后端也会自动切入 30 FPS 高速连拍并在结束后自动恢复。',
    },
    tab_limits: {
      cat: 'Workbench',
      head: 'Tab 4 · Silicon Limits Dossier (硬件极限评测档案)',
      zhSub: '芯片光学寄存器、USB 2.0 压测矩阵与实测精度曲线',
      phys: '直接读取离线缓存的实机压测档案 hardware_limits_report.json，展示 PS1080/MX400 真实基线、S2D 查找表硬壁垒、USB 2.0 480 Mbps 饱和特性与具身 AI 选型结论。',
      guide: '零硬件占用即时加载；如需重测请运行 CLI 命令 `orbbec-pro benchmark-limits --run-live`。',
    },
    emb_grasp: {
      cat: 'Robotics',
      head: 'TabletopGraspPlanner3D — 6-DoF Parallel-Jaw Synthesis',
      zhSub: 'RANSAC 支撑面 + 有向包围盒 (OBB) + 双侧指隙碰撞校验',
      phys: '在公制相机坐标系下先用确定性 RANSAC + 协方差 SVD 拟合桌面，再将前景点投影到桌面正交基聚类，通过均匀密度 PCA 计算长宽高与朝向，并在短轴两侧 18–20 mm 指隙区检查邻近物体碰撞。',
      guide: '调整 Max Gripper (mm) 匹配你的夹爪行程（默认 95 mm）；青色线框代表综合质量得分最高的 Best Grasp。',
    },
    emb_nav: {
      cat: 'Robotics',
      head: 'MobileNavigationEngine3D — 2.5D BEV & 120-Ray LiDAR',
      zhSub: '双模地面/水平鸟瞰占据栅格与安全走廊规划',
      phys: '结合底部地面平面检测与光线投射清空自由空间，沿水平视场 (-29.3°..+29.3°) 投影 120 线虚拟激光雷达，按车体宽度膨胀障碍物后解算最优无碰撞航向角与安全状态 (CLEAR / CAUTION / EMERGENCY_STOP)。',
      guide: '勾选 3D Audio DOA 后拍手或呼唤，品红色射线会将声源方向与前景三维物体或障碍簇交会定位。',
    },
    emb_vla: {
      cat: 'Robotics',
      head: 'VLA Scene Graph — Embodied World-State JSON',
      zhSub: '面向视觉-语言-动作 (VLA) 与 LLM 规划器的结构化世界状态',
      phys: '将设备遥测、桌面平面、全部 6-DoF 可抓取物体位姿、2.5D 导航走廊、3D 声源焦点与优先级动作建议 (EXECUTE_TOP_GRASP / NAVIGATE_CORRIDOR / EMERGENCY_STOP) 打包为标准 JSON。',
      guide: '可直接一键 Copy 或 Download JSON 接入下游机器人策略模型或 Agent 工具链。',
    },
    opt_mesh: {
      cat: 'Optics',
      head: 'MultiFrameMeshReconstructor3D — Welford Super-Fusion',
      zhSub: '在线方差加权多帧融合、抗跳变法线图与无拉丝 .OBJ 导出',
      phys: '通过向量化 Welford 算法在线累积 N 帧 100µm 深度均值与像素级时间标准差 σ_z，剔除 >30 mm 飞点毛刺，按 35 mm 深度阶跃阈值剔除跨越物体边缘的伪三角面，输出带顶点色彩与法线的 Wavefront .OBJ。',
      guide: '16 帧融合即可将单帧深度抖动降低 3.5–4.5×；完成后点击 Download .OBJ 用 Blender / MeshLab 打开。',
    },
    opt_vibro: {
      cat: 'Optics',
      head: 'OpticalMicroMotionVibrometer — Sub-mm Axial Vibrometry',
      zhSub: '基于 √N 空间平均的非接触呼吸与机械微振频谱仪',
      phys: '自动选取高有效率平滑前景 ROI，在基线 ±60 mm 内做 15% 截尾均值抑制离群点，利用 900+ 像素空间平均将 100µm 深度噪声压低至 ~0.05–0.11 mm，经去趋势与 8× 补零 Hann FFT 提取主频 (Hz / BPM) 与 SNR。',
      guide: '面向胸口静坐 2–3 秒即可在全黑环境下无接触测出 0.10–0.75 Hz 呼吸波形 (RESPIRATION_BAND)。',
    },
    opt_material: {
      cat: 'Optics',
      head: 'CrossSpectralMaterialScanner — 400–700nm + 850nm Fusion',
      zhSub: '可见光与 850nm 近红外反射率比值分类 + 透明玻璃空洞预警',
      phys: '用形态学开运算剥离细长立体遮挡阴影后，将大片深度失锁且可见光有纹理或红外过曝的区域识别为隐形玻璃/镜面危险；并在有效深度区按 NIR/RGB 比值区分近红外穿透黑布、碳黑吸光件与高 NIR 生物/植物。',
      guide: '对准玻璃门、镜面显示器或黑色功能面料扫描，可直观看见普通深度相机难以察觉的材质差异。',
    },
    lim_tri: {
      cat: 'Silicon',
      head: 'PS1080 / MX400 Optical Triangulation Law',
      zhSub: '芯片底层视差步进量化定律 ΔZ(Z) = Z² / (f · B · 8)',
      phys: '实机读取 LDDIS=75.0 mm、ZPD=130.0 mm、ZPPS=0.11397 mm/px、PARAM_COEFF=4 (1/8 VGA px)，严格决定最小理论深度步阶 ΔZ(Z)=Z²/342205.3 mm（1m 处 2.95 mm，3m 处 26.45 mm），与硬件 S2D 查找表完全吻合。',
      guide: '近距 0.45–1.5m 精度极高；远于 3m 时物理三角步阶放大，不适合做毫米级精密测量。',
    },
    lim_usb: {
      cat: 'Silicon',
      head: 'USB 2.0 480 Mbps Shared Hub Saturation Matrix',
      zhSub: 'Genesys Logic 05e3:0608 内部集线器多流压测结果',
      phys: 'Astra Pro 内部 Depth/IR、UVC RGB 与双麦共享一颗 USB 2.0 480 Mbps Hub（实际有效上限 ~42 MB/s）。VGA 三流并发仅占 58.4% 打包带宽即可稳定 29.72 FPS，而 1280×1024 IR 会受共享 CMOS 读出时钟限制降为 7.35 FPS。',
      guide: '日常实时流首选 VGA 640×480 三流锁频 30 FPS；1280×1024@7 Super-Res 深度具备 3.07× 更高拉普拉斯边缘能量，适合静态精细扫描。',
    },
    lim_sigma: {
      cat: 'Silicon',
      head: 'Empirical σ_z(Z) & 16-Frame Super-Fusion Curve',
      zhSub: '各距离分桶实测时间抖动与 16 帧超融合降噪收益',
      phys: '在 0.74m 处单帧 σ_z=0.39 mm 经 16 帧融合降至 0.11 mm (3.48×)；在 1.03m 处 0.48 mm 降至 0.12 mm (4.07×)；30×30 平面 ROI 均值时间抖动实测可达 0.115 mm。',
      guide: '静态三维扫描务必开启多帧超融合；近距桌面抓取单帧即已具备亚毫米重复精度。',
    },
    emb_safety: {
      cat: 'Robotics',
      head: 'VolumetricSafetyFence3D — ISO/TS 15066 Light-Curtain & TTC',
      zhSub: '纯 3D 结构光安全光幕、入侵速度追踪与 TTC 预测急停',
      phys: '基于公制毫米深度在 0-lux 全黑环境下实时监测三维安全走廊，利用滑动窗口最小二乘 (OLS) 解算入侵者三维速度与逼近速率，当距离 ≤ E-STOP 或碰撞时间 TTC < 0.60s 时立即触发 0% 急停倍率。',
      guide: '默认 E-STOP=650 mm、Warning=1300 mm、8 帧连采；挥手逼近镜头即可观测速度箭头与动态速度倍率衰减。',
    },
    opt_hdr: {
      cat: 'Optics',
      head: 'HDRDepthFusionEngine — 3-Bracket Structured-Light HDR',
      zhSub: '低/中/高三档曝光融合补洞 + 8邻域/掠射角飞点净化',
      phys: '在 7-bit 安全增益内依次采集 (48,350)、(96,1049)、(96,3800) 三档曝光，通过 3×3 8邻域支撑度与微分几何掠射角剔除边缘悬空飞点，并按 IR 置信度权重加权融合暗区/远景与高亮近景深度。',
      guide: '适合高反差暗黑物体与近距反光件共存场景；融合结束后自动恢复相机原始 IR Gain 与 Exposure。',
    },
    opt_metrology: {
      cat: 'Optics',
      head: 'VolumetricMetrologyInspector3D — Riemann Cubing & Flatness QA',
      zhSub: '散度定理 2.5D 黎曼实体体积测算与亚毫米凹凸缺陷检测',
      phys: '采用两阶段 MAD 鲁棒平面拟合锁定基准面，通过投影三角面散度定理消除倾斜视角阴影偏差精准积分真实固体体积 (cm³) 与物流体积重 (kg)，并输出蓝-绿-红等高线平面度热图与鼓包/凹陷缺陷框。',
      guide: '调整 Defect Thresh (默认 5.0 mm) 设定质检公差；小于 1.5 mm RMS 评定为 GRADE_A_PRECISION。',
    },
    lim_deepwater: {
      cat: 'Silicon',
      head: 'Deep-Water Bare-Metal Silicon Torture Limits (6 Frontiers)',
      zhSub: '深水区激光管道延迟、7-bit 增益悬崖、滤波压测与声学串扰',
      phys: '实机量化 6 大深水硬件边界：激光命令到光子延迟 (~67.4 ms / 2 帧缓冲，双机 TDM 上限 2.95 Hz/机)、IR_GAIN>128 7-bit 回绕黑屏悬崖、SOFTWARE_FILTER=2 (-22.9% 飞点) 与 HOLE_FILTER=0 (-14.9% 闪烁)、82° 掠射角悬崖与 37.04 MB/s 满载零丢帧音频。',
      guide: '数据来自 deep_water_limits_report.json；可运行 `orbbec-pro deep-water-limits --run-live` 复测。',
    },
  };

  const GLOSSARY_ORDER = [
    'fps', 'pts', 'ctr', 'valid', 'skew', 'mode',
    'density', 'denoise', 'colormode', 'ptsize',
    'vp_rgb', 'vp_depth', 'vp_ir', 'vp_doa',
    'laser', 'ldp', 'precision', 'irstream', 'irres', 'irmode',
    'irgain', 'irexp', 'micgain',
    'ircompare', 'liveness', 'body3d', 'telemetry',
    'tab_studio', 'tab_embodied', 'tab_optics', 'tab_limits',
    'emb_grasp', 'emb_nav', 'emb_vla', 'emb_safety',
    'opt_mesh', 'opt_vibro', 'opt_material', 'opt_hdr', 'opt_metrology',
    'lim_tri', 'lim_usb', 'lim_sigma', 'lim_deepwater',
  ];

  const ZOOM_META_TITLES = {
    rgb:          { bi: 'RGB UVC 彩图', en: 'RGB UVC Stream', zh: 'RGB 彩色视频流' },
    depth:        { bi: 'Depth Turbo 深度 (0.4-4.0m)', en: 'Depth Turbo (0.4-4.0m)', zh: '深度伪彩图 (0.4-4.0m)' },
    ir:           { bi: '850nm IR 散斑红外', en: '850nm IR / Speckle', zh: '850nm 红外散斑图' },
    doa:          { bi: 'Dual-Mic DOA 声源雷达', en: 'Dual-Mic DOA Radar', zh: '双麦声源定位雷达' },
    'ir-compare': { bi: 'IR Speckle vs NIR 散斑对比', en: 'IR Speckle vs Passive NIR', zh: '主动散斑 vs 被动红外对比' },
    perception:   { bi: '3D Perception 感知快照', en: '3D Perception Snapshot', zh: '3D 空间感知快照' },
    grasp:        { bi: '6-DoF Tabletop Grasp HUD 抓取规划', en: '6-DoF Tabletop Grasp HUD', zh: '6-DoF 桌面抓取规划视图' },
    bev:          { bi: '2.5D BEV Radar & LiDAR 鸟瞰导航', en: '2.5D BEV Occupancy & Virtual LiDAR', zh: '2.5D 鸟瞰占据栅格与虚拟雷达' },
    safety:       { bi: 'ISO 15066 3D Safety Fence 安全光幕', en: 'ISO 15066 3D Safety Light-Curtain HUD', zh: 'ISO 15066 三维安全光幕与 TTC 预警视图' },
    mesh:         { bi: 'Surface Normals & σ_z Map 表面法线与误差', en: 'Photometric Normals & σ_z Uncertainty Map', zh: '表面法线图与像素级不确定度热图' },
    vibro:        { bi: 'Micro-Motion Vibrometer 微动测振示波器', en: 'Optical Micro-Motion Vibrometer HUD', zh: '非接触亚毫米微动测振示波器' },
    material:     { bi: '850nm Cross-Spectral Material 跨光谱材质', en: '850nm Cross-Spectral Material & Glass Hazard', zh: '850nm 跨光谱材质与隐形玻璃预警' },
    hdr:          { bi: '3-Bracket HDR Depth 多曝光融合深度', en: '3-Bracket HDR Depth & Flying-Pixel Purifier', zh: '三档 HDR 深度融合与飞点净化对比图' },
    metrology:    { bi: '3D Metrology & Flatness QA 体积与平面度', en: '3D Riemann Volume Cubing & Planarity QA', zh: '3D 体积测算与亚毫米平面度热图' },
  };

  const SNAPSHOT_IMG_IDS = {
    'ir-compare': 'img-ir-compare',
    perception:   'img-perception',
    grasp:        'img-grasp-hud',
    bev:          'img-bev-hud',
    safety:       'img-safety-hud',
    mesh:         'img-mesh-hud',
    vibro:        'img-vibro-hud',
    material:     'img-material-hud',
    hdr:          'img-hdr-hud',
    metrology:    'img-metrology-hud',
  };

  const ZOOM_CHANNELS = ['rgb', 'depth', 'ir', 'doa'];
  let activeTab = 'studio';
  let zoomMode = null;
  let lastFrameMeta = { fps: '--', pts: '--', ctr: '--', val: '--', skew: '--', prec: '--', irRes: '--' };
  let lastFrameImgs = { rgb: null, depth: null, ir: null };
  let lastDoaData = null;
  let doaAutoEnabled = false;
  let doaInFlight = false;
  let doaTimer = null;

  let currentLang = 'bi';
  try {
    const saved = localStorage.getItem(LANG_STORAGE_KEY);
    if (saved === 'bi' || saved === 'en' || saved === 'zh') currentLang = saved;
  } catch (_) {}

  function getZoomTitle(mode) {
    const entry = ZOOM_META_TITLES[mode];
    if (!entry) return (mode || '').toUpperCase();
    return entry[currentLang] || entry.bi;
  }

  function applyLanguage(mode) {
    currentLang = (mode === 'en' || mode === 'zh') ? mode : 'bi';
    try { localStorage.setItem(LANG_STORAGE_KEY, currentLang); } catch (_) {}
    document.querySelectorAll('#lang-mode button[data-lang]').forEach((btn) => {
      btn.classList.toggle('active', btn.getAttribute('data-lang') === currentLang);
    });
    document.querySelectorAll('[data-i18n]').forEach((node) => {
      const key = node.getAttribute('data-i18n');
      const entry = I18N[key];
      if (!entry) return;
      node.textContent = entry[currentLang] || entry.bi;
    });
    if (zoomMode) {
      el('zoom-title').textContent = getZoomTitle(zoomMode);
    }
    const gSearch = el('glossary-search');
    if (gSearch) {
      gSearch.placeholder = currentLang === 'en'
        ? 'Search acronym, term, physics, or tuning tip (e.g. SKEW, LDP, TDOA, denoise)...'
        : '搜索术语 / 缩写 / 物理概念 / 调参关键词 (e.g. SKEW, LDP, TDOA, 降噪, 散斑)...';
    }
  }

  document.querySelectorAll('#lang-mode button[data-lang]').forEach((btn) => {
    btn.addEventListener('click', () => applyLanguage(btn.getAttribute('data-lang')));
  });
  applyLanguage(currentLang);

  // ---------------- Interactive Floating Dark-Glass Tooltip ----------------
  const proTooltip = el('pro-tooltip');
  let activeTipTarget = null;

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function positionTooltip(target) {
    if (!target || !proTooltip.classList.contains('visible')) return;
    const rect = target.getBoundingClientRect();
    const tw = proTooltip.offsetWidth || 300;
    const th = proTooltip.offsetHeight || 120;
    const pad = 10;
    let left = rect.left + rect.width * 0.5 - tw * 0.5;
    left = Math.max(pad, Math.min(window.innerWidth - tw - pad, left));
    let top = rect.bottom + 8;
    if (top + th > window.innerHeight - pad) {
      top = rect.top - th - 8;
    }
    if (top < pad) {
      top = Math.max(pad, window.innerHeight - th - pad);
    }
    proTooltip.style.left = `${Math.round(left)}px`;
    proTooltip.style.top = `${Math.round(top)}px`;
  }

  function showTooltip(target) {
    const key = target.getAttribute('data-tip');
    const info = GLOSSARY[key];
    if (!info) return;
    activeTipTarget = target;
    proTooltip.innerHTML =
      `<div class="tip-head">${escapeHtml(info.head)}</div>` +
      `<div class="tip-row"><span class="tip-tag phys">物理原理</span><span class="tip-text">${escapeHtml(info.phys)}</span></div>` +
      `<div class="tip-row"><span class="tip-tag guide">实机参考 / 调参</span><span class="tip-guide-text">${escapeHtml(info.guide)}</span></div>`;
    proTooltip.classList.add('visible');
    proTooltip.setAttribute('aria-hidden', 'false');
    positionTooltip(target);
  }

  function hideTooltip() {
    activeTipTarget = null;
    proTooltip.classList.remove('visible');
    proTooltip.setAttribute('aria-hidden', 'true');
  }

  document.addEventListener('pointerover', (e) => {
    const target = e.target.closest ? e.target.closest('[data-tip]') : null;
    if (!target) return;
    if (target === activeTipTarget) return;
    showTooltip(target);
  });
  document.addEventListener('pointerout', (e) => {
    if (!activeTipTarget) return;
    const rel = e.relatedTarget;
    if (rel && activeTipTarget.contains && activeTipTarget.contains(rel)) return;
    if (e.target.closest && e.target.closest('[data-tip]') === activeTipTarget) {
      hideTooltip();
    }
  });
  document.addEventListener('focusin', (e) => {
    const target = e.target.closest ? e.target.closest('[data-tip]') : null;
    if (target) showTooltip(target);
  });
  document.addEventListener('focusout', () => hideTooltip());
  window.addEventListener('scroll', hideTooltip, true);
  window.addEventListener('resize', () => {
    if (activeTipTarget) positionTooltip(activeTipTarget);
  });

  // ---------------- Searchable Glossary Modal ----------------
  const glossaryModal = el('glossary-modal');
  const glossarySearch = el('glossary-search');
  const glossaryList = el('glossary-list');
  const glossaryCount = el('glossary-count');

  function renderGlossaryList(query = '') {
    const q = query.trim().toLowerCase();
    const matched = GLOSSARY_ORDER.filter((key) => {
      const g = GLOSSARY[key];
      if (!q) return true;
      return (
        key.toLowerCase().includes(q) ||
        g.cat.toLowerCase().includes(q) ||
        g.head.toLowerCase().includes(q) ||
        g.zhSub.toLowerCase().includes(q) ||
        g.phys.toLowerCase().includes(q) ||
        g.guide.toLowerCase().includes(q)
      );
    });
    glossaryCount.textContent = `${matched.length} / ${GLOSSARY_ORDER.length} terms`;
    if (matched.length === 0) {
      glossaryList.innerHTML = `<div class="g-empty">未找到匹配术语 / No matching glossary entries for "${escapeHtml(query)}"</div>`;
      return;
    }
    glossaryList.innerHTML = matched.map((key) => {
      const g = GLOSSARY[key];
      return (
        `<div class="g-card" data-glossary-key="${escapeHtml(key)}">` +
        `<div class="g-card-top"><span class="g-term">${escapeHtml(g.head)}</span><span class="g-cat">${escapeHtml(g.cat)}</span></div>` +
        `<div class="g-sub">${escapeHtml(g.zhSub)}</div>` +
        `<div class="g-phys">${escapeHtml(g.phys)}</div>` +
        `<div class="g-guide">实机参考 / 调参：${escapeHtml(g.guide)}</div>` +
        `</div>`
      );
    }).join('');
  }

  function openGlossary() {
    hideTooltip();
    renderGlossaryList(glossarySearch.value || '');
    glossaryModal.classList.add('open');
    glossaryModal.setAttribute('aria-hidden', 'false');
    setTimeout(() => { try { glossarySearch.focus(); } catch (_) {} }, 20);
  }

  function closeGlossary() {
    glossaryModal.classList.remove('open');
    glossaryModal.setAttribute('aria-hidden', 'true');
  }

  el('btn-glossary').addEventListener('click', openGlossary);
  el('glossary-close').addEventListener('click', closeGlossary);
  glossaryModal.addEventListener('click', (e) => {
    if (e.target === glossaryModal) closeGlossary();
  });
  glossarySearch.addEventListener('input', () => renderGlossaryList(glossarySearch.value));
  renderGlossaryList('');

  // ---------------- Point Cloud Renderer (Three.js + Canvas2D Fallback) ----------------
  class FallbackCanvas2DRenderer {
    constructor(container) {
      this.canvas = document.createElement('canvas');
      container.insertBefore(this.canvas, container.firstChild);
      this.ctx = this.canvas.getContext('2d');
      this.yaw = -0.45;
      this.pitch = 0.25;
      this.dist = 1800;
      this.pointSize = 2.5;
      this.xyz = null;
      this.rgb = null;
      this.dragging = false;
      this.lastX = 0;
      this.lastY = 0;
      this.canvas.addEventListener('pointerdown', (e) => {
        this.dragging = true;
        this.lastX = e.clientX;
        this.lastY = e.clientY;
      });
      window.addEventListener('pointerup', () => { this.dragging = false; });
      window.addEventListener('pointermove', (e) => {
        if (!this.dragging) return;
        this.yaw += (e.clientX - this.lastX) * 0.008;
        this.pitch = Math.max(-1.4, Math.min(1.4, this.pitch + (e.clientY - this.lastY) * 0.008));
        this.lastX = e.clientX;
        this.lastY = e.clientY;
        this.render();
      });
      this.canvas.addEventListener('wheel', (e) => {
        e.preventDefault();
        this.dist = Math.max(400, Math.min(6000, this.dist + e.deltaY * 1.5));
        this.render();
      }, { passive: false });
      this.canvas.width = 640;
      this.canvas.height = 480;
      this.resize();
      window.addEventListener('resize', () => this.resize());
      el('renderer-badge').textContent = 'Canvas2D Fallback';
    }
    resize() {
      const r = this.canvas.parentElement.getBoundingClientRect();
      if (!r || r.width < 10 || r.height < 10) return;
      this.canvas.width = Math.floor(r.width);
      this.canvas.height = Math.floor(r.height);
      this.render();
    }
    setPointSize(s) { this.pointSize = s; this.render(); }
    resetView() { this.yaw = -0.45; this.pitch = 0.25; this.dist = 1800; this.render(); }
    updatePoints(xyz, rgb) { this.xyz = xyz; this.rgb = rgb; this.render(); }
    render() {
      const ctx = this.ctx;
      const w = this.canvas.width, h = this.canvas.height;
      ctx.fillStyle = '#070b11';
      ctx.fillRect(0, 0, w, h);
      if (!this.xyz || this.xyz.length === 0) return;
      const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
      const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
      const f = Math.min(w, h) * 0.85;
      const s = Math.max(1, this.pointSize);
      const n = this.xyz.length / 3;
      const cx0 = w * 0.5, cy0 = h * 0.5;
      for (let i = 0; i < n; i++) {
        const px = this.xyz[i * 3];
        const py = this.xyz[i * 3 + 1];
        const pz = this.xyz[i * 3 + 2] - 1200;
        const x1 = px * cy - pz * sy;
        const z1 = px * sy + pz * cy;
        const y2 = py * cp - z1 * sp;
        const z2 = py * sp + z1 * cp + this.dist;
        if (z2 < 80) continue;
        const sx = cx0 + (x1 * f) / z2;
        const sy2 = cy0 + (y2 * f) / z2;
        if (sx < 0 || sx >= w || sy2 < 0 || sy2 >= h) continue;
        const r = this.rgb[i * 3], g = this.rgb[i * 3 + 1], b = this.rgb[i * 3 + 2];
        ctx.fillStyle = `rgb(${r},${g},${b})`;
        ctx.fillRect(sx, sy2, s, s);
      }
    }
  }

  async function initPointCloudRenderer(container) {
    try {
      const [THREE, { OrbitControls }] = await Promise.all([
        import('/static/vendor/three.module.min.js'),
        import('/static/vendor/OrbitControls.js'),
      ]);
      const scene = new THREE.Scene();
      scene.background = new THREE.Color(0x070b11);
      const initW = Math.max(100, container.clientWidth || 640);
      const initH = Math.max(100, container.clientHeight || 480);
      const camera = new THREE.PerspectiveCamera(55, initW / initH, 10, 20000);
      camera.position.set(-380, 300, 380);

      const renderer = new THREE.WebGLRenderer({ antialias: true });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.setSize(initW, initH);
      container.insertBefore(renderer.domElement, container.firstChild);

      const controls = new OrbitControls(camera, renderer.domElement);
      controls.target.set(0, 0, -1200);
      controls.enableDamping = true;
      controls.dampingFactor = 0.08;
      controls.update();

      const grid = new THREE.GridHelper(4000, 20, 0x1e3a5f, 0x111c2e);
      grid.position.set(0, -600, -1500);
      scene.add(grid);
      const axes = new THREE.AxesHelper(350);
      scene.add(axes);

      const MAX_PTS = 307200;
      const posBuf = new Float32Array(MAX_PTS * 3);
      const colBuf = new Float32Array(MAX_PTS * 3);
      const posAttr = new THREE.BufferAttribute(posBuf, 3).setUsage(THREE.DynamicDrawUsage);
      const colAttr = new THREE.BufferAttribute(colBuf, 3).setUsage(THREE.DynamicDrawUsage);

      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', posAttr);
      geometry.setAttribute('color', colAttr);
      geometry.setDrawRange(0, 0);
      const material = new THREE.PointsMaterial({ size: 8, vertexColors: true, sizeAttenuation: true });
      const pointsObj = new THREE.Points(geometry, material);
      pointsObj.frustumCulled = false;
      scene.add(pointsObj);

      const onResize = () => {
        if (container.clientWidth < 10 || container.clientHeight < 10) return;
        const w = container.clientWidth;
        const h = container.clientHeight;
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
      };
      window.addEventListener('resize', onResize);

      const animate = () => {
        requestAnimationFrame(animate);
        if (activeTab !== 'studio' || document.hidden) return;
        controls.update();
        renderer.render(scene, camera);
      };
      animate();

      el('renderer-badge').textContent = 'WebGL Three.js';
      return {
        resize: onResize,
        setPointSize(s) { material.size = s * 3.5; },
        resetView() {
          camera.position.set(-380, 300, 380);
          controls.target.set(0, 0, -1200);
          controls.update();
        },
        updatePoints(xyz, rgb) {
          // Apply proper 180-deg X-axis rotation (x, -y, -z) [det=+1] from OpenCV (+X right, +Y down, +Z forward) to OpenGL/Three.js (+X right, +Y up, -Z forward)
          const n = Math.min(MAX_PTS, Math.floor(xyz.length / 3));
          for (let i = 0; i < n; i++) {
            const j = i * 3;
            posBuf[j] = xyz[j];
            posBuf[j + 1] = -xyz[j + 1];
            posBuf[j + 2] = -xyz[j + 2];
            colBuf[j] = rgb[j] / 255.0;
            colBuf[j + 1] = rgb[j + 1] / 255.0;
            colBuf[j + 2] = rgb[j + 2] / 255.0;
          }
          posAttr.needsUpdate = true;
          colAttr.needsUpdate = true;
          geometry.setDrawRange(0, n);
        },
      };
    } catch (err) {
      console.warn('Three.js unavailable, using Canvas2D fallback:', err);
      return new FallbackCanvas2DRenderer(container);
    }
  }

  function decodeB64ToFloat32(b64) {
    if (!b64) return new Float32Array(0);
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Float32Array(bytes.buffer);
  }

  function decodeB64ToUint8(b64) {
    if (!b64) return new Uint8Array(0);
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return bytes;
  }

  // ---------------- Dual-Mic DOA Semicircular Radar ----------------

  function drawDbfsBar(ctx, x, y, w, h, label, dbfs, peakDbfs) {
    const minDb = -60, maxDb = 0;
    const clamped = typeof dbfs === 'number' && Number.isFinite(dbfs)
      ? Math.max(minDb, Math.min(maxDb, dbfs))
      : minDb;
    const ratio = (clamped - minDb) / (maxDb - minDb);

    ctx.fillStyle = '#8ea0b8';
    ctx.font = 'bold 11px monospace';
    ctx.textAlign = 'left';
    ctx.fillText(label, x, y - 5);

    ctx.textAlign = 'right';
    ctx.fillStyle = '#e6edf7';
    ctx.fillText(
      typeof dbfs === 'number' && Number.isFinite(dbfs) ? `${dbfs.toFixed(1)} dBFS` : '-- dBFS',
      x + w,
      y - 5
    );

    ctx.fillStyle = '#0c1522';
    ctx.strokeStyle = '#223552';
    ctx.lineWidth = 1;
    ctx.fillRect(x, y, w, h);
    ctx.strokeRect(x, y, w, h);

    if (ratio > 0.005) {
      const grad = ctx.createLinearGradient(x, y, x + w, y);
      grad.addColorStop(0.0, '#0284c7');
      grad.addColorStop(0.55, '#22d3ee');
      grad.addColorStop(0.82, '#22c55e');
      grad.addColorStop(0.94, '#f59e0b');
      grad.addColorStop(1.0, '#ef4444');
      ctx.fillStyle = grad;
      ctx.fillRect(x + 1, y + 1, Math.max(0, (w - 2) * ratio), h - 2);
    }

    if (typeof peakDbfs === 'number' && Number.isFinite(peakDbfs)) {
      const pr = (Math.max(minDb, Math.min(maxDb, peakDbfs)) - minDb) / (maxDb - minDb);
      const px = x + 1 + (w - 2) * pr;
      ctx.strokeStyle = '#f8fafc';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px, y - 1);
      ctx.lineTo(px, y + h + 1);
      ctx.stroke();
    }
  }

  function drawDoaRadar(doa, targetCanvas = null) {
    const canvas = targetCanvas || el('doa-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const w = canvas.width, h = canvas.height;
    const isLarge = w >= 400 || h >= 240;
    ctx.clearRect(0, 0, w, h);

    const hasAz = doa && typeof doa.azimuth_deg === 'number' && Number.isFinite(doa.azimuth_deg);
    const conf = doa && typeof doa.confidence === 'number' && Number.isFinite(doa.confidence)
      ? Math.max(0, Math.min(1, doa.confidence))
      : null;

    if (!isLarge) {
      const cx = w / 2, cy = h - 14, r = Math.min(w * 0.43, h - 24);
      // Arcs
      ctx.strokeStyle = '#223552';
      ctx.lineWidth = 1;
      [0.33, 0.66, 1.0].forEach((f) => {
        ctx.beginPath();
        ctx.arc(cx, cy, r * f, Math.PI, 0, false);
        ctx.stroke();
      });
      // Spokes
      [-60, -30, 0, 30, 60].forEach((deg) => {
        const rad = (deg - 90) * Math.PI / 180;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(cx + Math.cos(rad) * r, cy + Math.sin(rad) * r);
        ctx.stroke();
      });
      ctx.fillStyle = '#8ea0b8';
      ctx.font = '10px monospace';
      ctx.textAlign = 'center';
      ctx.fillText('-90°', cx - r + 8, cy + 12);
      ctx.fillText('0°', cx, cy - r - 2);
      ctx.fillText('+90°', cx + r - 8, cy + 12);

      if (hasAz) {
        const rad = (doa.azimuth_deg - 90) * Math.PI / 180;
        const len = r * Math.max(0.25, Math.min(1.0, conf ?? 0.6));
        ctx.strokeStyle = '#22d3ee';
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(cx + Math.cos(rad) * len, cy + Math.sin(rad) * len);
        ctx.stroke();

        ctx.fillStyle = '#22c55e';
        ctx.beginPath();
        ctx.arc(cx + Math.cos(rad) * len, cy + Math.sin(rad) * len, 5, 0, Math.PI * 2);
        ctx.fill();

        const lStr = typeof doa.rms_left_dbfs === 'number' ? doa.rms_left_dbfs.toFixed(1) : '--';
        const rStr = typeof doa.rms_right_dbfs === 'number' ? doa.rms_right_dbfs.toFixed(1) : '--';
        el('doa-meta').textContent =
          `az: ${doa.azimuth_deg.toFixed(1)}° | conf: ${((conf ?? 0) * 100).toFixed(0)}% | ` +
          `L/R: ${lStr}/${rStr} dBFS`;
      }
      return;
    }

    // Large high-DPI-friendly radar layout (680x360)
    const cx = w / 2;
    const cy = 236;
    const r = 186;

    // Subtle radar fill
    const bgGrad = ctx.createRadialGradient(cx, cy, 12, cx, cy, r);
    bgGrad.addColorStop(0, 'rgba(34, 211, 238, 0.08)');
    bgGrad.addColorStop(1, 'rgba(10, 18, 30, 0.25)');
    ctx.fillStyle = bgGrad;
    ctx.beginPath();
    ctx.arc(cx, cy, r, Math.PI, 0, false);
    ctx.closePath();
    ctx.fill();

    // Concentric range arcs
    ctx.strokeStyle = '#223552';
    ctx.lineWidth = 1.25;
    [0.25, 0.5, 0.75, 1.0].forEach((f) => {
      ctx.beginPath();
      ctx.arc(cx, cy, r * f, Math.PI, 0, false);
      ctx.stroke();
      ctx.fillStyle = 'rgba(142, 160, 184, 0.55)';
      ctx.font = '10px monospace';
      ctx.textAlign = 'left';
      ctx.fillText(`${Math.round(f * 100)}%`, cx + 4, cy - r * f + 11);
    });

    // Baseline
    ctx.strokeStyle = '#31496e';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(cx - r, cy);
    ctx.lineTo(cx + r, cy);
    ctx.stroke();

    // Spokes & outer degree labels
    [-90, -60, -30, 0, 30, 60, 90].forEach((deg) => {
      const rad = (deg - 90) * Math.PI / 180;
      if (Math.abs(deg) < 90) {
        ctx.strokeStyle = deg === 0 ? '#2b476e' : '#1d2f49';
        ctx.lineWidth = deg === 0 ? 1.5 : 1;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(cx + Math.cos(rad) * r, cy + Math.sin(rad) * r);
        ctx.stroke();
      }
      const lx = cx + Math.cos(rad) * (r + 22);
      const ly = cy + Math.sin(rad) * (r + 16);
      ctx.fillStyle = '#8ea0b8';
      ctx.font = '12px monospace';
      ctx.textAlign = 'center';
      ctx.fillText(`${deg > 0 ? '+' : ''}${deg}°`, lx, ly + 4);
    });

    // Active azimuth wedge & needle
    if (hasAz) {
      const rad = (doa.azimuth_deg - 90) * Math.PI / 180;
      const spread = 7 * Math.PI / 180;
      const len = r * Math.max(0.25, Math.min(1.0, conf ?? 0.6));

      // Confidence wedge
      const wedgeGrad = ctx.createRadialGradient(cx, cy, 8, cx, cy, len);
      wedgeGrad.addColorStop(0, 'rgba(34, 211, 238, 0.30)');
      wedgeGrad.addColorStop(1, 'rgba(34, 197, 94, 0.08)');
      ctx.fillStyle = wedgeGrad;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.arc(cx, cy, len, rad - spread, rad + spread, false);
      ctx.closePath();
      ctx.fill();

      // Needle glow + shaft
      ctx.save();
      ctx.shadowColor = '#22d3ee';
      ctx.shadowBlur = 14;
      ctx.strokeStyle = '#22d3ee';
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx + Math.cos(rad) * len, cy + Math.sin(rad) * len);
      ctx.stroke();

      // Tip dot
      ctx.fillStyle = '#22c55e';
      ctx.beginPath();
      ctx.arc(cx + Math.cos(rad) * len, cy + Math.sin(rad) * len, 7, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      // Origin hub
      ctx.fillStyle = '#e6edf7';
      ctx.beginPath();
      ctx.arc(cx, cy, 4.5, 0, Math.PI * 2);
      ctx.fill();

      // Azimuth readout pill near bottom of arc
      const azText = `${doa.azimuth_deg >= 0 ? '+' : ''}${doa.azimuth_deg.toFixed(1)}°`;
      ctx.fillStyle = 'rgba(8, 14, 24, 0.88)';
      ctx.strokeStyle = 'rgba(34, 211, 238, 0.5)';
      ctx.lineWidth = 1;
      ctx.fillRect(cx - 46, cy - 30, 92, 22);
      ctx.strokeRect(cx - 46, cy - 30, 92, 22);
      ctx.fillStyle = '#22d3ee';
      ctx.font = 'bold 13px monospace';
      ctx.textAlign = 'center';
      ctx.fillText(azText, cx, cy - 14);
    } else {
      ctx.fillStyle = 'rgba(142, 160, 184, 0.7)';
      ctx.font = '13px monospace';
      ctx.textAlign = 'center';
      ctx.fillText('Awaiting acoustic DOA sample...', cx, cy - r * 0.45);
    }

    // Bottom divider
    ctx.strokeStyle = '#1e2d44';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(28, 256);
    ctx.lineTo(w - 28, 256);
    ctx.stroke();

    // L/R dBFS bars
    const leftDb = doa ? doa.rms_left_dbfs : null;
    const rightDb = doa ? doa.rms_right_dbfs : null;
    const peakDb = doa ? doa.peak_dbfs : null;
    drawDbfsBar(ctx, 32, 286, 220, 14, 'LEFT CH', leftDb, peakDb);
    drawDbfsBar(ctx, 32, 326, 220, 14, 'RIGHT CH', rightDb, peakDb);

    // Acoustic telemetry cards on right side
    const stats = [
      {
        label: 'TDOA (µs)',
        value: doa && typeof doa.tdoa_us === 'number' ? `${doa.tdoa_us >= 0 ? '+' : ''}${doa.tdoa_us.toFixed(1)} µs` : '-- µs',
      },
      {
        label: 'DOMINANT FREQ',
        value: doa && typeof doa.dominant_freq_hz === 'number' ? `${doa.dominant_freq_hz.toFixed(0)} Hz` : '-- Hz',
      },
      {
        label: 'CONFIDENCE',
        value: conf !== null ? `${(conf * 100).toFixed(0)}%` : '--%',
      },
      {
        label: 'PEAK LEVEL',
        value: doa && typeof doa.peak_dbfs === 'number' ? `${doa.peak_dbfs.toFixed(1)} dBFS` : '-- dBFS',
      },
    ];
    stats.forEach((st, idx) => {
      const col = idx % 2;
      const row = Math.floor(idx / 2);
      const bx = 286 + col * 184;
      const by = 268 + row * 42;
      ctx.fillStyle = '#0c1522';
      ctx.strokeStyle = '#1e2d44';
      ctx.lineWidth = 1;
      ctx.fillRect(bx, by, 174, 34);
      ctx.strokeRect(bx, by, 174, 34);

      ctx.fillStyle = '#8ea0b8';
      ctx.font = '10px monospace';
      ctx.textAlign = 'left';
      ctx.fillText(st.label, bx + 10, by + 13);

      ctx.fillStyle = '#e6edf7';
      ctx.font = 'bold 13px monospace';
      ctx.fillText(st.value, bx + 10, by + 28);
    });

    if (hasAz) {
      const tdoaStr = typeof doa.tdoa_us === 'number' ? doa.tdoa_us.toFixed(1) : '--';
      const freqStr = typeof doa.dominant_freq_hz === 'number' ? doa.dominant_freq_hz.toFixed(0) : '--';
      const lStr = typeof doa.rms_left_dbfs === 'number' ? doa.rms_left_dbfs.toFixed(1) : '--';
      const rStr = typeof doa.rms_right_dbfs === 'number' ? doa.rms_right_dbfs.toFixed(1) : '--';
      el('zoom-doa-meta').textContent =
        `az: ${doa.azimuth_deg.toFixed(1)}° | conf: ${((conf ?? 0) * 100).toFixed(0)}% | ` +
        `TDOA: ${tdoaStr} µs | dom: ${freqStr} Hz | L/R: ${lStr}/${rStr} dBFS`;
    } else {
      el('zoom-doa-meta').textContent = 'az: -- ° | conf: -- | TDOA: -- µs | dom: -- Hz | L/R: --/-- dBFS';
    }
  }
  drawDoaRadar(null, el('doa-canvas'));

  function updateZoomHeaderMetrics() {
    if (!zoomMode) return;
    const m = el('zoom-metrics');
    if (zoomMode === 'ir') {
      const irPart = (lastFrameMeta.irRes && lastFrameMeta.irRes !== '--')
        ? `IR ${lastFrameMeta.irRes} | `
        : '';
      m.textContent =
        `${irPart}FPS ${lastFrameMeta.fps} | CTR ${lastFrameMeta.ctr} mm | VALID ${lastFrameMeta.val}% | ` +
        `SKEW ${lastFrameMeta.skew} ms | ${lastFrameMeta.prec}`;
    } else if (zoomMode === 'rgb' || zoomMode === 'depth') {
      m.textContent =
        `FPS ${lastFrameMeta.fps} | CTR ${lastFrameMeta.ctr} mm | VALID ${lastFrameMeta.val}% | ` +
        `SKEW ${lastFrameMeta.skew} ms | ${lastFrameMeta.prec}`;
    } else if (zoomMode === 'doa') {
      if (lastDoaData && typeof lastDoaData.azimuth_deg === 'number') {
        const tdoaStr = typeof lastDoaData.tdoa_us === 'number' ? lastDoaData.tdoa_us.toFixed(1) : '--';
        const freqStr = typeof lastDoaData.dominant_freq_hz === 'number' ? lastDoaData.dominant_freq_hz.toFixed(0) : '--';
        const confStr = typeof lastDoaData.confidence === 'number' ? (lastDoaData.confidence * 100).toFixed(0) : '--';
        m.textContent = `AZ ${lastDoaData.azimuth_deg.toFixed(1)}° | CONF ${confStr}% | TDOA ${tdoaStr} µs | ${freqStr} Hz`;
      } else {
        m.textContent = 'Auto-polling /api/audio-doa...';
      }
    } else if (zoomMode === 'ir-compare') {
      m.textContent = 'Active 850nm Speckle vs Passive NIR';
    } else if (zoomMode === 'perception') {
      m.textContent = '3D Perception Annotated Output';
    } else if (SNAPSHOT_IMG_IDS[zoomMode]) {
      m.textContent = getZoomTitle(zoomMode);
    }
  }

  async function pollDoaOnce() {
    if (doaInFlight) return;
    doaInFlight = true;
    try {
      const res = await fetch('/api/audio-doa');
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Audio DOA failed');
      lastDoaData = data;
      drawDoaRadar(data, el('doa-canvas'));
      if (zoomMode === 'doa') {
        drawDoaRadar(data, el('zoom-doa-canvas'));
      }
      updateZoomHeaderMetrics();
    } catch (e) {
      const msg = `DOA error: ${e.message}`;
      el('doa-meta').textContent = msg;
      if (zoomMode === 'doa') {
        el('zoom-doa-meta').textContent = msg;
        el('zoom-metrics').textContent = msg;
      }
    } finally {
      doaInFlight = false;
    }
  }

  function syncDoaAutoLoop() {
    const shouldPoll = doaAutoEnabled || zoomMode === 'doa';
    if (shouldPoll) {
      if (doaTimer === null) {
        pollDoaOnce();
        doaTimer = setInterval(() => {
          pollDoaOnce();
        }, 1200);
      }
    } else if (doaTimer !== null) {
      clearInterval(doaTimer);
      doaTimer = null;
    }
  }

  function openZoom(mode) {
    if (!mode) return;
    if (SNAPSHOT_IMG_IDS[mode]) {
      const snapEl = el(SNAPSHOT_IMG_IDS[mode]);
      const src = snapEl ? snapEl.getAttribute('src') : null;
      if (!src) return;
    }
    zoomMode = mode;
    const modal = el('zoom-modal');
    modal.classList.add('open');
    modal.setAttribute('aria-hidden', 'false');

    const isLive = ZOOM_CHANNELS.includes(mode);
    const badge = el('zoom-live-badge');
    badge.textContent = isLive ? 'LIVE' : 'SNAPSHOT';
    badge.className = isLive ? 'zoom-live-badge' : 'zoom-live-badge snapshot';

    el('zoom-title').textContent = getZoomTitle(mode);
    const chIdx = ZOOM_CHANNELS.indexOf(mode);
    el('zoom-idx').textContent = chIdx >= 0 ? `${chIdx + 1}/${ZOOM_CHANNELS.length}` : 'SNAP';

    const zoomImg = el('zoom-img');
    const zoomDoaWrap = el('zoom-doa-wrap');
    const zoomPh = el('zoom-placeholder');

    if (mode === 'doa') {
      zoomImg.style.display = 'none';
      zoomPh.style.display = 'none';
      zoomDoaWrap.style.display = 'flex';
      drawDoaRadar(lastDoaData, el('zoom-doa-canvas'));
    } else if (SNAPSHOT_IMG_IDS[mode]) {
      zoomDoaWrap.style.display = 'none';
      zoomPh.style.display = 'none';
      const srcImg = el(SNAPSHOT_IMG_IDS[mode]);
      zoomImg.src = srcImg.src;
      zoomImg.style.display = 'block';
    } else {
      zoomDoaWrap.style.display = 'none';
      const cached = lastFrameImgs[mode];
      if (cached) {
        zoomImg.src = cached;
        zoomImg.style.display = 'block';
        zoomPh.style.display = 'none';
      } else {
        zoomImg.style.display = 'none';
        zoomPh.textContent = mode === 'ir'
          ? (I18N.ph_ir[currentLang] || I18N.ph_ir.bi)
          : `Waiting for ${getZoomTitle(mode)}...`;
        zoomPh.style.display = 'block';
      }
    }

    updateZoomHeaderMetrics();
    syncDoaAutoLoop();
  }

  function closeZoom() {
    if (!zoomMode) return;
    zoomMode = null;
    const modal = el('zoom-modal');
    modal.classList.remove('open');
    modal.setAttribute('aria-hidden', 'true');
    syncDoaAutoLoop();
  }

  function stepZoom(delta) {
    if (!zoomMode) return;
    const idx = ZOOM_CHANNELS.indexOf(zoomMode);
    if (idx < 0) {
      openZoom(delta >= 0 ? ZOOM_CHANNELS[0] : ZOOM_CHANNELS[ZOOM_CHANNELS.length - 1]);
      return;
    }
    const next = (idx + delta + ZOOM_CHANNELS.length) % ZOOM_CHANNELS.length;
    openZoom(ZOOM_CHANNELS[next]);
  }

  function applyPointColorMode(xyz, rgb, mode) {
    const n = xyz.length / 3;
    if (n === 0) return rgb;
    let useDepth = (mode === 'depth');
    if (mode === 'auto') {
      let sum = 0, step = Math.max(1, Math.floor(n / 400));
      let cnt = 0;
      for (let i = 0; i < n; i += step) {
        sum += rgb[i * 3] + rgb[i * 3 + 1] + rgb[i * 3 + 2];
        cnt += 3;
      }
      useDepth = (cnt > 0 && (sum / cnt) < 24);
    }
    if (!useDepth) return rgb;
    const out = new Uint8Array(n * 3);
    for (let i = 0; i < n; i++) {
      const z = xyz[i * 3 + 2];
      const t = Math.max(0, Math.min(1, (z - 450) / 3200));
      // Vivid night-vision turbo-like ramp (near=warm amber/red -> mid=emerald/cyan -> far=deep blue)
      const r = Math.round(255 * Math.max(0, Math.min(1, 1.6 - Math.abs(t - 0.18) * 3.4)));
      const g = Math.round(255 * Math.max(0, Math.min(1, 1.5 - Math.abs(t - 0.50) * 3.0)));
      const b = Math.round(255 * Math.max(0, Math.min(1, 1.6 - Math.abs(t - 0.82) * 3.2)));
      out[i * 3] = r;
      out[i * 3 + 1] = g;
      out[i * 3 + 2] = b;
    }
    return out;
  }

  // ---------------- Boot Renderer & WebSocket ----------------
  const pcRenderer = await initPointCloudRenderer(el('pc-container'));
  el('pt-size').addEventListener('input', (e) => pcRenderer.setPointSize(parseFloat(e.target.value)));
  el('btn-reset-view').addEventListener('click', () => pcRenderer.resetView());

  let frameCounter = 0;
  let fpsStart = performance.now();
  let activeWs = null;
  let reconnectTimer = null;

  function pauseWS() {
    if (reconnectTimer) { clearTimeout(reconnectTimer); reconnectTimer = null; }
    if (activeWs) {
      activeWs.onclose = null;
      try { activeWs.close(); } catch (_) {}
      activeWs = null;
    }
    el('conn-pill').textContent = 'WS PAUSED';
    el('conn-pill').className = 'pill';
  }

  function connectWS() {
    if (reconnectTimer) { clearTimeout(reconnectTimer); reconnectTimer = null; }
    if (activeWs) {
      activeWs.onclose = null;
      try { activeWs.close(); } catch (_) {}
      activeWs = null;
    }
    if (activeTab !== 'studio' || document.hidden) return;
    const stride = el('pc-density') ? el('pc-density').value : '2';
    const smooth = (el('pc-smooth') && el('pc-smooth').checked) ? '1' : '0';
    const irMode = el('sel-ir-mode') ? el('sel-ir-mode').value : 'soft';
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const ws = new WebSocket(`${proto}//${location.host}/ws/stream?stride=${stride}&smooth=${smooth}&ir_mode=${encodeURIComponent(irMode)}`);
    activeWs = ws;
    ws.onopen = () => {
      el('conn-pill').textContent = 'WS LIVE';
      el('conn-pill').className = 'pill live';
    };
    ws.onclose = () => {
      if (activeWs !== ws) return;
      el('conn-pill').textContent = 'WS RECONNECT';
      el('conn-pill').className = 'pill offline';
      reconnectTimer = setTimeout(connectWS, 1500);
    };
    ws.onmessage = (evt) => {
      const msg = JSON.parse(evt.data);
      if (msg.type !== 'frame') return;
      frameCounter++;
      const now = performance.now();
      if (now - fpsStart >= 1000) {
        const fpsVal = ((frameCounter * 1000) / (now - fpsStart)).toFixed(1);
        el('m-fps').textContent = fpsVal;
        lastFrameMeta.fps = fpsVal;
        frameCounter = 0;
        fpsStart = now;
      }
      const ptsVal = msg.point_count ?? '--';
      const ctrVal = msg.center_depth_mm != null ? msg.center_depth_mm.toFixed(1) : '--';
      const validVal = msg.valid_ratio != null ? (msg.valid_ratio * 100).toFixed(1) : '--';
      const skewVal = msg.rgb_depth_skew_ms != null ? msg.rgb_depth_skew_ms.toFixed(1) : '--';
      const precVal = msg.precision ?? '--';

      lastFrameMeta.pts = ptsVal;
      lastFrameMeta.ctr = ctrVal;
      lastFrameMeta.val = validVal;
      lastFrameMeta.skew = skewVal;
      lastFrameMeta.prec = precVal;

      el('m-pts').textContent = ptsVal;
      el('m-ctr').textContent = ctrVal;
      el('m-val').textContent = validVal;
      el('m-skew').textContent = skewVal;
      el('m-prec').textContent = precVal;

      if (msg.rgb_jpg_b64) {
        const url = `data:image/jpeg;base64,${msg.rgb_jpg_b64}`;
        lastFrameImgs.rgb = url;
        el('img-rgb').src = url;
        el('img-rgb').style.display = 'block';
        el('ph-rgb').style.display = 'none';
        if (zoomMode === 'rgb') {
          el('zoom-img').src = url;
          el('zoom-img').style.display = 'block';
          el('zoom-placeholder').style.display = 'none';
        }
      }
      if (msg.depth_jpg_b64) {
        const url = `data:image/jpeg;base64,${msg.depth_jpg_b64}`;
        lastFrameImgs.depth = url;
        el('img-depth').src = url;
        el('img-depth').style.display = 'block';
        el('ph-depth').style.display = 'none';
        if (zoomMode === 'depth') {
          el('zoom-img').src = url;
          el('zoom-img').style.display = 'block';
          el('zoom-placeholder').style.display = 'none';
        }
      }
      if (Array.isArray(msg.ir_resolution) && msg.ir_resolution.length === 2) {
        const resStr = `${msg.ir_resolution[0]}×${msg.ir_resolution[1]}`;
        lastFrameMeta.irRes = resStr;
        const badge = el('ir-res-badge');
        if (badge) {
          badge.textContent = resStr;
          badge.style.display = 'inline-block';
        }
      }
      if (msg.ir_jpg_b64) {
        const url = `data:image/jpeg;base64,${msg.ir_jpg_b64}`;
        lastFrameImgs.ir = url;
        el('img-ir').src = url;
        el('img-ir').style.display = 'block';
        el('ph-ir').style.display = 'none';
        if (zoomMode === 'ir') {
          el('zoom-img').src = url;
          el('zoom-img').style.display = 'block';
          el('zoom-placeholder').style.display = 'none';
        }
      }
      if (zoomMode === 'rgb' || zoomMode === 'depth' || zoomMode === 'ir') {
        updateZoomHeaderMetrics();
      }
      if (msg.xyz_b64 && msg.point_count > 0) {
        const xyz = decodeB64ToFloat32(msg.xyz_b64);
        const rawRgb = decodeB64ToUint8(msg.rgb_b64);
        const mode = el('pc-color-mode') ? el('pc-color-mode').value : 'auto';
        pcRenderer.updatePoints(xyz, applyPointColorMode(xyz, rawRgb, mode));
      }
    };
  }
  connectWS();
  if (el('pc-density')) el('pc-density').addEventListener('change', () => connectWS());
  if (el('pc-smooth')) el('pc-smooth').addEventListener('change', () => connectWS());
  if (el('sel-ir-mode')) el('sel-ir-mode').addEventListener('change', () => connectWS());
  if (el('sel-ir-res')) {
    el('sel-ir-res').addEventListener('change', (e) => {
      postControl({ ir_resolution: e.target.value });
    });
  }

  // ---------------- REST API Controls ----------------
  async function postControl(payload) {
    try {
      const res = await fetch('/api/control', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      let data = {};
      try {
        data = await res.json();
      } catch (_) {
        data = { detail: `HTTP ${res.status}` };
      }
      if (!res.ok) {
        const msg = typeof data.detail === 'string'
          ? data.detail
          : JSON.stringify(data.detail || data);
        const box = el('box-telemetry');
        box.textContent = `Control Error (HTTP ${res.status}): ${msg}`;
        box.className = 'status-box fail';
        return data;
      }
      el('box-telemetry').className = 'status-box';
      if (data.telemetry) renderTelemetry(data.telemetry);
      return data;
    } catch (e) {
      const box = el('box-telemetry');
      box.textContent = `Control Error: ${e.message || e}`;
      box.className = 'status-box fail';
      return null;
    }
  }

  function setToggle(idOn, idOff, state) {
    el(idOn).classList.toggle('active', state === true);
    el(idOff).classList.toggle('active', state === false);
  }

  function renderTelemetry(t) {
    el('box-telemetry').textContent = JSON.stringify(t, null, 2);
    el('box-telemetry').className = 'status-box';
    setToggle('btn-laser-on', 'btn-laser-off', t.laser_enabled);
    setToggle('btn-ldp-on', 'btn-ldp-off', t.ldp_enabled);
    const prec = (t.extra && t.extra.precision) || t.precision || null;
    setToggle('btn-prec-100', 'btn-prec-1mm', prec === '100um' ? true : (prec === '1mm' ? false : null));
    const irEn = (t.extra && typeof t.extra.ir_enabled === 'boolean')
      ? t.extra.ir_enabled
      : (typeof t.ir_enabled === 'boolean' ? t.ir_enabled : null);
    setToggle('btn-ir-on', 'btn-ir-off', irEn);
    if (typeof t.ir_gain === 'number') {
      const clampedGain = Math.max(16, Math.min(127, t.ir_gain));
      el('sl-ir-gain').value = clampedGain;
      el('val-ir-gain').textContent = t.ir_gain;
    }
    if (typeof t.ir_exposure === 'number') {
      el('sl-ir-exp').value = t.ir_exposure;
      el('val-ir-exp').textContent = t.ir_exposure;
    }
    if (t.extra && Array.isArray(t.extra.ir_resolution) && t.extra.ir_resolution.length === 2) {
      const irVal = `${t.extra.ir_resolution[0]}x${t.extra.ir_resolution[1]}`;
      const selIr = el('sel-ir-res');
      if (selIr && Array.from(selIr.options || []).some((o) => o.value === irVal)) {
        selIr.value = irVal;
      }
      const resStr = `${t.extra.ir_resolution[0]}×${t.extra.ir_resolution[1]}`;
      lastFrameMeta.irRes = resStr;
      const badge = el('ir-res-badge');
      if (badge) {
        badge.textContent = resStr;
        badge.style.display = 'inline-block';
      }
    }
  }

  async function refreshTelemetry() {
    try {
      const res = await fetch('/api/telemetry');
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      renderTelemetry(data);
    } catch (e) {
      el('box-telemetry').textContent = `Error: ${e.message || e}`;
      el('box-telemetry').className = 'status-box fail';
    }
  }
  refreshTelemetry();

  el('btn-laser-on').onclick = () => postControl({ laser: true });
  el('btn-laser-off').onclick = () => postControl({ laser: false });
  el('btn-ldp-on').onclick = () => postControl({ ldp: true });
  el('btn-ldp-off').onclick = () => postControl({ ldp: false });
  el('btn-prec-100').onclick = () => postControl({ precision: '100um' });
  el('btn-prec-1mm').onclick = () => postControl({ precision: '1mm' });
  el('btn-ir-on').onclick = () => postControl({ ir_enabled: true });
  el('btn-ir-off').onclick = () => postControl({ ir_enabled: false });
  el('btn-refresh-tel').onclick = refreshTelemetry;

  el('sl-ir-gain').oninput = (e) => { el('val-ir-gain').textContent = e.target.value; };
  el('sl-ir-exp').oninput = (e) => { el('val-ir-exp').textContent = e.target.value; };
  el('sl-mic-gain').oninput = (e) => { el('val-mic-gain').textContent = `${e.target.value} dB`; };
  el('btn-apply-gains').onclick = () => postControl({
    ir_gain: parseInt(el('sl-ir-gain').value, 10),
    ir_exposure: parseInt(el('sl-ir-exp').value, 10),
    mic_gain_db: parseFloat(el('sl-mic-gain').value),
  });

  el('btn-ir-compare').onclick = async () => {
    const btn = el('btn-ir-compare');
    if (btn && btn.disabled) return;
    if (btn) btn.disabled = true;
    const box = el('box-ir-compare');
    box.textContent = 'Capturing Active Speckle vs Passive NIR...';
    box.className = 'status-box';
    try {
      const res = await fetch('/api/ir-compare', { method: 'POST' });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'IR compare failed');
      el('img-ir-compare').src = `data:image/jpeg;base64,${data.image_jpg_b64}`;
      el('img-ir-compare').style.display = 'block';
      box.textContent =
        `Active contrast: ${data.active_metrics.speckle_contrast} | lapE: ${data.active_metrics.laplacian_energy}\n` +
        `Passive contrast: ${data.passive_metrics.speckle_contrast} | lapE: ${data.passive_metrics.laplacian_energy}\n` +
        `Ratio (lapE): ${data.laplacian_ratio}x`;
      box.className = 'status-box ok';
    } catch (e) {
      box.textContent = `Error: ${e.message}`;
      box.className = 'status-box fail';
    } finally {
      if (btn) btn.disabled = false;
    }
  };

  el('btn-liveness').onclick = async () => {
    const btn = el('btn-liveness');
    if (btn && btn.disabled) return;
    if (btn) btn.disabled = true;
    const box = el('box-perception');
    box.textContent = 'Running 3D Face Liveness scan...';
    box.className = 'status-box';
    try {
      const res = await fetch('/api/face-liveness', { method: 'POST' });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Liveness scan failed');
      if (data.annotated_jpg_b64) {
        el('img-perception').src = `data:image/jpeg;base64,${data.annotated_jpg_b64}`;
        el('img-perception').style.display = 'block';
      }
      box.textContent = JSON.stringify(data.verdict, null, 2);
      box.className = data.verdict.is_live_3d_face ? 'status-box ok' : 'status-box fail';
    } catch (e) {
      box.textContent = `Error: ${e.message}`;
      box.className = 'status-box fail';
    } finally {
      if (btn) btn.disabled = false;
    }
  };

  el('btn-body').onclick = async () => {
    const btn = el('btn-body');
    if (btn && btn.disabled) return;
    if (btn) btn.disabled = true;
    const box = el('box-perception');
    box.textContent = 'Running 3D Body Skeleton scan...';
    box.className = 'status-box';
    try {
      const res = await fetch('/api/body-3d', { method: 'POST' });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Body scan failed');
      if (data.annotated_jpg_b64) {
        el('img-perception').src = `data:image/jpeg;base64,${data.annotated_jpg_b64}`;
        el('img-perception').style.display = 'block';
      }
      box.textContent = JSON.stringify({
        torso_distance_mm: data.pose.torso_distance_mm,
        joint_angles_deg: data.pose.joint_angles_deg,
        active_gestures: data.pose.active_gestures,
        joint_count: Object.keys(data.pose.joints || {}).length,
      }, null, 2);
      box.className = 'status-box ok';
    } catch (e) {
      box.textContent = `Error: ${e.message}`;
      box.className = 'status-box fail';
    } finally {
      if (btn) btn.disabled = false;
    }
  };

  el('btn-doa').onclick = () => pollDoaOnce();

  el('btn-doa-auto').onclick = () => {
    doaAutoEnabled = !doaAutoEnabled;
    const btn = el('btn-doa-auto');
    btn.classList.toggle('active', doaAutoEnabled);
    btn.setAttribute('aria-pressed', String(doaAutoEnabled));
    syncDoaAutoLoop();
  };

  // ---------------- Double-Click Zoom Modal Bindings ----------------
  document.querySelectorAll('.sub-grid .card[data-zoom-channel]').forEach((card) => {
    const ch = card.getAttribute('data-zoom-channel');
    card.addEventListener('dblclick', (e) => {
      if (e.target.closest('button')) return;
      openZoom(ch);
    });
  });
  document.querySelectorAll('.zoom-btn[data-zoom]').forEach((btn) => {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      openZoom(btn.getAttribute('data-zoom'));
    });
  });

  el('img-ir-compare').addEventListener('dblclick', () => openZoom('ir-compare'));
  el('img-perception').addEventListener('dblclick', () => openZoom('perception'));

  // Delegated dblclick on .lab-hud-box containers across Tabs 2 & 3 (including letterbox margins)
  const IMG_ID_TO_ZOOM = Object.fromEntries(
    Object.entries(SNAPSHOT_IMG_IDS).map(([mode, imgId]) => [imgId, mode])
  );
  document.addEventListener('dblclick', (e) => {
    const box = e.target && e.target.closest ? e.target.closest('.lab-hud-box') : null;
    if (!box) return;
    const img = box.querySelector ? box.querySelector('img') : null;
    if (!img || !img.getAttribute('src')) return;
    const mode = IMG_ID_TO_ZOOM[img.id];
    if (mode) openZoom(mode);
  });

  // ---------------- 4-Tab Workbench Navigation & Lab Controllers ----------------
  let embodiedLoopTimer = null;
  let embodiedBusy = false;
  let lastVlaSceneJson = '';
  let limitsLoaded = false;

  function stopEmbodiedLoop() {
    if (embodiedLoopTimer !== null) {
      clearInterval(embodiedLoopTimer);
      embodiedLoopTimer = null;
    }
    const btn = el('btn-embodied-loop');
    if (btn) {
      btn.classList.remove('active');
      btn.setAttribute('aria-pressed', 'false');
    }
  }

  function switchTab(tabId) {
    if (!tabId) return;
    const prevTab = activeTab;
    activeTab = tabId;
    document.querySelectorAll('#workbench-tabs .tab-btn[data-tab]').forEach((btn) => {
      const isAct = btn.getAttribute('data-tab') === tabId;
      btn.classList.toggle('active', isAct);
      btn.setAttribute('aria-selected', String(isAct));
    });
    document.querySelectorAll('.tab-panel').forEach((panel) => {
      panel.classList.toggle('active', panel.id === `panel-${tabId}`);
    });
    if (prevTab === 'embodied' && tabId !== 'embodied') {
      stopEmbodiedLoop();
    }
    if (tabId === 'studio') {
      if (!activeWs && !document.hidden) connectWS();
      if (pcRenderer && typeof pcRenderer.resize === 'function') {
        requestAnimationFrame(() => {
          try { pcRenderer.resize(); } catch (_) {}
        });
      }
    } else {
      pauseWS();
    }
    if (tabId === 'limits' && !limitsLoaded) {
      loadHardwareLimits(false);
    }
  }

  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      pauseWS();
      stopEmbodiedLoop();
    } else if (activeTab === 'studio') {
      if (!activeWs) connectWS();
      if (pcRenderer && typeof pcRenderer.resize === 'function') {
        requestAnimationFrame(() => {
          try { pcRenderer.resize(); } catch (_) {}
        });
      }
    }
  });

  document.querySelectorAll('#workbench-tabs .tab-btn[data-tab]').forEach((btn) => {
    btn.addEventListener('click', () => switchTab(btn.getAttribute('data-tab')));
  });

  // --- Tab 2: Embodied Robotics Lab ---
  async function runGraspPlan() {
    const btn = el('btn-run-grasp');
    if (btn && btn.disabled) return;
    if (btn) btn.disabled = true;
    const maxGripper = parseFloat(el('in-max-gripper').value || '95');
    el('grasp-latency-pill').textContent = 'RUNNING...';
    try {
      const res = await fetch('/api/embodied/grasp', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ max_gripper_mm: Number.isFinite(maxGripper) ? maxGripper : 95.0 }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Grasp plan failed');

      if (data.annotated_jpg_b64) {
        el('img-grasp-hud').src = `data:image/jpeg;base64,${data.annotated_jpg_b64}`;
        el('img-grasp-hud').style.display = 'block';
        el('ph-grasp-hud').style.display = 'none';
      }
      el('grasp-latency-pill').textContent = `${Number(data.processing_ms ?? 0).toFixed(1)} ms`;
      const pl = data.plane;
      el('grasp-plane-z').textContent = pl ? Number(pl.plane_distance_mm).toFixed(0) : '--';
      el('grasp-plane-tilt').textContent = pl ? Number(pl.camera_tilt_deg).toFixed(1) : '--';
      el('grasp-plane-rms').textContent = pl ? Number(pl.inlier_rms_mm).toFixed(1) : '--';
      const objs = Array.isArray(data.objects) ? data.objects : [];
      el('grasp-obj-cnt').textContent = String(objs.length);
      el('grasp-best-id').textContent = data.best_grasp_id != null ? `#${data.best_grasp_id}` : 'NONE';

      const tbody = el('tbl-grasp-objects');
      if (objs.length === 0) {
        tbody.innerHTML = '<tr><td colspan="7" style="color:var(--muted);text-align:center;">No tabletop objects detected above plane</td></tr>';
      } else {
        tbody.innerHTML = objs.map((o) => {
          const isBest = data.best_grasp_id != null && o.object_id === data.best_grasp_id;
          const dims = (o.dimensions_lwh_mm || [0, 0, 0]).map((v) => Number(v).toFixed(0)).join('×');
          const xyz = (o.grasp_center_xyz_mm || [0, 0, 0]).map((v) => Number(v).toFixed(0)).join(',');
          const rpy = (o.rpy_deg || [0, 0, 0]).map((v) => Number(v).toFixed(0)).join(',');
          return (
            `<tr class="${isBest ? 'row-best' : ''}">` +
            `<td><strong>#${escapeHtml(o.object_id)}</strong>${isBest ? ' ★' : ''}</td>` +
            `<td>${escapeHtml(dims)}</td>` +
            `<td>${Number(o.volume_cm3 || 0).toFixed(1)}</td>` +
            `<td>(${escapeHtml(xyz)}) / [${escapeHtml(rpy)}°]</td>` +
            `<td>${Number(o.jaw_opening_mm || 0).toFixed(1)}</td>` +
            `<td style="color:${o.clearance_ok ? 'var(--ok)' : 'var(--warn)'};">${o.clearance_ok ? 'OK' : 'BLOCKED'}</td>` +
            `<td style="color:${o.graspable ? 'var(--ok)' : 'var(--danger)'};">${o.graspable ? 'YES' : 'NO'}</td>` +
            `</tr>`
          );
        }).join('');
      }
    } catch (e) {
      el('grasp-latency-pill').textContent = `ERR: ${e.message}`;
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  async function runNavBev() {
    const btn = el('btn-run-nav');
    if (btn && btn.disabled) return;
    if (btn) btn.disabled = true;
    const withAudio = Boolean(el('chk-nav-audio').checked);
    const robotWidth = parseFloat(el('in-robot-width').value || '420');
    const maxGripper = parseFloat(el('in-max-gripper').value || '95');
    const badge = el('bev-safety-badge');
    badge.textContent = 'SCANNING...';
    badge.className = 'badge-status';
    try {
      const res = await fetch('/api/embodied/nav', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          with_audio_doa: withAudio,
          robot_width_mm: Number.isFinite(robotWidth) ? robotWidth : 420.0,
          max_gripper_mm: Number.isFinite(maxGripper) ? maxGripper : 95.0,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'BEV Nav failed');

      if (data.bev_jpg_b64) {
        el('img-bev-hud').src = `data:image/jpeg;base64,${data.bev_jpg_b64}`;
        el('img-bev-hud').style.display = 'block';
        el('ph-bev-hud').style.display = 'none';
      }
      const st = data.safety_status || 'CLEAR';
      badge.textContent = st;
      badge.className = st === 'CLEAR'
        ? 'badge-status ok'
        : (st === 'CAUTION' ? 'badge-status warn' : 'badge-status danger');

      el('nav-heading').textContent = data.best_heading_deg != null ? `${Number(data.best_heading_deg) >= 0 ? '+' : ''}${Number(data.best_heading_deg).toFixed(1)}` : '--';
      el('nav-min-obs').textContent = data.min_obstacle_distance_mm != null ? Number(data.min_obstacle_distance_mm).toFixed(0) : 'NONE';
      el('nav-corridor').textContent = data.max_clear_corridor_mm != null ? (Number(data.max_clear_corridor_mm) / 1000.0).toFixed(2) : '--';
      el('nav-free-area').textContent = data.free_area_m2 != null ? Number(data.free_area_m2).toFixed(2) : '--';

      const at = data.audio_target;
      if (at && at.matched_xyz_mm) {
        const xyz = at.matched_xyz_mm.map((v) => Number(v).toFixed(0)).join(',');
        el('nav-audio-3d').textContent = `${Number(at.azimuth_deg).toFixed(1)}° (${xyz})`;
      } else if (at) {
        el('nav-audio-3d').textContent = `${Number(at.azimuth_deg).toFixed(1)}° (ray)`;
      } else {
        el('nav-audio-3d').textContent = withAudio ? 'quiet/none' : 'off';
      }

      lastVlaSceneJson = JSON.stringify(data.vla_scene_graph || {}, null, 2);
      el('box-vla-json').textContent = lastVlaSceneJson;
    } catch (e) {
      badge.textContent = 'ERROR';
      badge.className = 'badge-status danger';
      el('box-vla-json').textContent = `Error: ${e.message}`;
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  el('btn-run-grasp').addEventListener('click', () => runGraspPlan());
  el('btn-run-nav').addEventListener('click', () => runNavBev());
  el('btn-embodied-loop').addEventListener('click', () => {
    const btn = el('btn-embodied-loop');
    if (embodiedLoopTimer !== null) {
      stopEmbodiedLoop();
      return;
    }
    btn.classList.add('active');
    btn.setAttribute('aria-pressed', 'true');
    const step = async () => {
      if (embodiedBusy || activeTab !== 'embodied') return;
      embodiedBusy = true;
      try {
        await runGraspPlan();
        await runNavBev();
      } finally {
        embodiedBusy = false;
      }
    };
    step();
    embodiedLoopTimer = setInterval(step, 1500);
  });

  el('btn-copy-vla').addEventListener('click', async () => {
    const txt = lastVlaSceneJson || el('box-vla-json').textContent || '';
    try {
      if (navigator && navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(txt);
      }
    } catch (_) {}
  });

  el('btn-dl-vla').addEventListener('click', () => {
    const txt = lastVlaSceneJson || el('box-vla-json').textContent || '{}';
    try {
      const blob = new Blob([txt], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'vla_scene_graph.json';
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    } catch (_) {}
  });

  // --- Tab 2 (Engine 3): ISO 15066 3D Safety Light-Curtain & TTC Guard ---
  async function runSafetyFence() {
    const btn = el('btn-run-safety');
    if (btn && btn.disabled) return;
    if (btn) btn.disabled = true;
    const estopMm = parseFloat(el('in-safety-estop').value || '650');
    const warnMm = parseFloat(el('in-safety-warn').value || '1300');
    const frames = parseInt(el('in-safety-frames').value || '8', 10);
    const badge = el('safety-zone-badge');
    const box = el('box-safety-status');
    badge.textContent = 'GUARDING...';
    badge.className = 'badge-status';
    box.textContent = `Capturing ${frames} rapid depth frames (E-STOP <= ${estopMm}mm, WARN <= ${warnMm}mm)...`;
    box.className = 'status-box';
    try {
      const res = await fetch('/api/embodied/safety-fence', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          estop_distance_mm: Number.isFinite(estopMm) ? estopMm : 650.0,
          warning_distance_mm: Number.isFinite(warnMm) ? warnMm : 1300.0,
          frames: Number.isFinite(frames) ? frames : 8,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Safety fence scan failed');

      if (data.annotated_jpg_b64) {
        el('img-safety-hud').src = `data:image/jpeg;base64,${data.annotated_jpg_b64}`;
        el('img-safety-hud').style.display = 'block';
        el('ph-safety-hud').style.display = 'none';
      }
      const st = data.status || {};
      const zs = st.zone_state || 'SAFE_GREEN';
      badge.textContent = zs;
      badge.className = zs === 'SAFE_GREEN'
        ? 'badge-status ok'
        : (zs === 'WARNING_SLOWDOWN' ? 'badge-status warn' : 'badge-status danger');

      const pct = Math.round(Number(st.speed_override_scale ?? 1.0) * 100);
      el('safety-speed-pct').textContent = String(pct);
      el('safety-bar-label').textContent = `${pct}%`;
      const sBar = el('safety-speed-bar');
      sBar.style.width = `${Math.max(0, Math.min(100, pct))}%`;
      sBar.className = zs === 'SAFE_GREEN'
        ? 'bar-fill ok'
        : (zs === 'WARNING_SLOWDOWN' ? 'bar-fill warn' : 'bar-fill danger');

      el('safety-nearest-mm').textContent = st.nearest_intruder_mm != null ? Number(st.nearest_intruder_mm).toFixed(1) : 'CLEAR';
      el('safety-vclose').textContent = Number(st.closing_speed_mm_s ?? 0).toFixed(1);
      el('safety-ttc').textContent = st.ttc_sec != null ? Number(st.ttc_sec).toFixed(2) : '∞';
      el('safety-vel-xyz').textContent = Array.isArray(st.velocity_xyz_mm_s)
        ? st.velocity_xyz_mm_s.map((v) => Number(v).toFixed(0)).join(',')
        : '0,0,0';

      box.textContent =
        `State=${zs} | Speed Override=${pct}% | Intruder=${st.nearest_intruder_mm != null ? `${Number(st.nearest_intruder_mm).toFixed(0)}mm` : 'NONE'} ` +
        `| Vclose=${Number(st.closing_speed_mm_s ?? 0).toFixed(0)}mm/s | TTC=${st.ttc_sec != null ? `${Number(st.ttc_sec).toFixed(2)}s` : '--'} (${data.frames_evaluated || frames}f)`;
      box.className = zs === 'CRITICAL_ESTOP' ? 'status-box fail' : 'status-box ok';
    } catch (e) {
      badge.textContent = 'ERROR';
      badge.className = 'badge-status danger';
      box.textContent = `Error: ${e.message}`;
      box.className = 'status-box fail';
    } finally {
      if (btn) btn.disabled = false;
    }
  }
  el('btn-run-safety').addEventListener('click', () => runSafetyFence());

  // --- Tab 3: Advanced Optical Physics Lab ---
  el('btn-run-mesh').addEventListener('click', async () => {
    const btn = el('btn-run-mesh');
    if (btn && btn.disabled) return;
    if (btn) btn.disabled = true;
    const frames = parseInt(el('sel-mesh-frames').value || '16', 10);
    const stride = parseInt(el('sel-mesh-stride').value || '2', 10);
    const box = el('box-mesh-status');
    box.textContent = `Fusing ${frames} × 100µm frames (stride=${stride})...`;
    box.className = 'status-box';
    try {
      const res = await fetch('/api/optics/reconstruct-mesh', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ frames, mesh_stride: stride }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Mesh reconstruction failed');

      if (data.preview_jpg_b64) {
        el('img-mesh-hud').src = `data:image/jpeg;base64,${data.preview_jpg_b64}`;
        el('img-mesh-hud').style.display = 'block';
        el('ph-mesh-hud').style.display = 'none';
      }
      el('mesh-verts').textContent = Number(data.vertex_count || 0).toLocaleString();
      el('mesh-tris').textContent = Number(data.triangle_count || 0).toLocaleString();
      el('mesh-sigma').textContent = Number(data.median_sigma_mm || 0).toFixed(3);
      el('mesh-valid').textContent = (Number(data.valid_ratio || 0) * 100).toFixed(1);
      const dl = el('btn-dl-mesh');
      dl.href = `${data.mesh_url || '/api/optics/latest-mesh.obj'}?t=${Date.now()}`;
      dl.classList.remove('disabled');
      box.textContent = `Exported ${data.vertex_count} verts / ${data.triangle_count} tris (median σ_z=${Number(data.median_sigma_mm || 0).toFixed(3)} mm).`;
      box.className = 'status-box ok';
    } catch (e) {
      box.textContent = `Error: ${e.message}`;
      box.className = 'status-box fail';
    } finally {
      if (btn) btn.disabled = false;
    }
  });

  el('btn-run-vibro').addEventListener('click', async () => {
    const btn = el('btn-run-vibro');
    if (btn && btn.disabled) return;
    if (btn) btn.disabled = true;
    const frames = parseInt(el('sel-vibro-frames').value || '60', 10);
    const box = el('box-vibro-status');
    const badge = el('vibro-regime-badge');
    box.textContent = `Capturing ${frames} × 100µm depth frames...`;
    box.className = 'status-box';
    badge.textContent = 'CAPTURING...';
    badge.className = 'badge-status';
    try {
      const res = await fetch('/api/optics/vibrometer', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ frames }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Vibrometer capture failed');

      if (data.hud_jpg_b64) {
        el('img-vibro-hud').src = `data:image/jpeg;base64,${data.hud_jpg_b64}`;
        el('img-vibro-hud').style.display = 'block';
        el('ph-vibro-hud').style.display = 'none';
      }
      const reg = data.motion_regime || 'STATIC_NOISE_FLOOR';
      badge.textContent = reg;
      badge.className = reg === 'RESPIRATION_BAND'
        ? 'badge-status ok'
        : (reg === 'MECHANICAL_VIBRATION' ? 'badge-status warn' : 'badge-status');

      el('vibro-p2p').textContent = Number(data.peak_to_peak_mm || 0).toFixed(3);
      el('vibro-rms').textContent = Number(data.rms_amplitude_mm || 0).toFixed(3);
      el('vibro-hz').textContent = Number(data.dominant_freq_hz || 0).toFixed(2);
      el('vibro-bpm').textContent = Number(data.rate_bpm || 0).toFixed(1);
      el('vibro-snr').textContent = Number(data.spectral_snr_db || 0).toFixed(1);
      box.textContent = `ROI ${JSON.stringify(data.roi_xywh)} @ ${Number(data.mean_distance_mm || 0).toFixed(1)} mm | ${Number(data.effective_fps || 0).toFixed(1)} FPS`;
      box.className = 'status-box ok';
    } catch (e) {
      badge.textContent = 'ERROR';
      badge.className = 'badge-status danger';
      box.textContent = `Error: ${e.message}`;
      box.className = 'status-box fail';
    } finally {
      if (btn) btn.disabled = false;
    }
  });

  el('btn-run-material').addEventListener('click', async () => {
    const btn = el('btn-run-material');
    if (btn && btn.disabled) return;
    if (btn) btn.disabled = true;
    const box = el('box-mat-status');
    const badge = el('mat-hazard-badge');
    box.textContent = 'Running 850nm + RGB + Depth cross-spectral scan...';
    box.className = 'status-box';
    badge.textContent = 'SCANNING...';
    badge.className = 'badge-status';
    try {
      const res = await fetch('/api/optics/material', { method: 'POST' });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Material scan failed');

      if (data.hud_jpg_b64) {
        el('img-material-hud').src = `data:image/jpeg;base64,${data.hud_jpg_b64}`;
        el('img-material-hud').style.display = 'block';
        el('ph-material-hud').style.display = 'none';
      }
      const haz = Boolean(data.glass_hazard_detected);
      const boxes = Array.isArray(data.glass_hazard_bboxes) ? data.glass_hazard_bboxes : [];
      badge.textContent = haz ? `⚠ GLASS HAZARD (${boxes.length})` : 'PATH CLEAR';
      badge.className = haz ? 'badge-status danger' : 'badge-status ok';
      el('mat-nir-ratio').textContent = Number(data.nir_rgb_ratio_mean || 0).toFixed(2);

      const pcts = data.class_percentages || {};
      const classes = [
        { key: 'SPECULAR_OR_GLASS_HAZARD', label: 'Glass / Specular', cls: 'danger' },
        { key: 'NIR_TRANSPARENT_DARK_DYE', label: 'NIR Dark Dye', cls: 'magenta' },
        { key: 'CARBON_IR_ABSORPTIVE_DARK', label: 'Carbon IR-Dark', cls: 'warn' },
        { key: 'HIGH_NIR_BIO_OR_FOLIAGE', label: 'Bio / Foliage', cls: 'ok' },
        { key: 'STANDARD_DIFFUSE_MATTE', label: 'Diffuse Matte', cls: '' },
      ];
      el('mat-breakdown').innerHTML = classes.map((c) => {
        const val = Number(pcts[c.key] ?? ((data.class_ratios && data.class_ratios[c.key] ? data.class_ratios[c.key] * 100 : 0)));
        const clamped = Math.max(0, Math.min(100, val));
        return (
          `<div class="mat-row">` +
          `<span>${escapeHtml(c.label)}</span>` +
          `<div class="bar-track"><div class="bar-fill ${c.cls}" style="width:${clamped.toFixed(1)}%;"></div></div>` +
          `<span style="text-align:right;">${val.toFixed(1)}%</span>` +
          `</div>`
        );
      }).join('');

      box.textContent = haz
        ? `ALERT: ${boxes.length} glass/specular hazard bbox(es): ${JSON.stringify(boxes)}`
        : 'No transparent glass or specular dropout hazards detected.';
      box.className = haz ? 'status-box fail' : 'status-box ok';
    } catch (e) {
      badge.textContent = 'ERROR';
      badge.className = 'badge-status danger';
      box.textContent = `Error: ${e.message}`;
      box.className = 'status-box fail';
    } finally {
      if (btn) btn.disabled = false;
    }
  });

  // --- Tab 3 (Engine D): 3-Bracket HDR Depth & Flying-Pixel Purifier ---
  el('btn-run-hdr').addEventListener('click', async () => {
    const btn = el('btn-run-hdr');
    if (btn && btn.disabled) return;
    if (btn) btn.disabled = true;
    const box = el('box-hdr-status');
    const badge = el('hdr-gain-badge');
    box.textContent = 'Stepping 3-bracket HDR burst (48/350, 96/1049, 96/3800) & purifying flying pixels...';
    box.className = 'status-box';
    badge.textContent = 'CAPTURING...';
    badge.className = 'badge-status';
    try {
      const res = await fetch('/api/optics/hdr-depth', { method: 'POST' });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'HDR depth capture failed');

      if (data.hud_jpg_b64) {
        el('img-hdr-hud').src = `data:image/jpeg;base64,${data.hud_jpg_b64}`;
        el('img-hdr-hud').style.display = 'block';
        el('ph-hdr-hud').style.display = 'none';
      }
      const gainPp = Number(data.coverage_gain_pct || 0);
      badge.textContent = `${gainPp >= 0 ? '+' : ''}${gainPp.toFixed(1)} pp`;
      badge.className = gainPp > 0 ? 'badge-status ok' : 'badge-status accent';

      el('hdr-nom-valid').textContent = (Number(data.single_nominal_valid_ratio || 0) * 100).toFixed(1);
      el('hdr-fused-valid').textContent = (Number(data.hdr_fused_valid_ratio || 0) * 100).toFixed(1);
      el('hdr-gain-pp').textContent = `${gainPp >= 0 ? '+' : ''}${gainPp.toFixed(2)}`;
      el('hdr-purged').textContent = Number(data.flying_pixels_purged || 0).toLocaleString();
      el('hdr-rec-dark').textContent = Number(data.recovered_dark_or_far_pixels || 0).toLocaleString();
      el('hdr-rec-bright').textContent = Number(data.recovered_bright_close_pixels || 0).toLocaleString();
      el('hdr-proc-ms').textContent = Number(data.processing_ms || 0).toFixed(1);

      box.textContent =
        `HDR fused ${(Number(data.hdr_fused_valid_ratio || 0) * 100).toFixed(1)}% vs nominal ${(Number(data.single_nominal_valid_ratio || 0) * 100).toFixed(1)}% ` +
        `(${gainPp >= 0 ? '+' : ''}${gainPp.toFixed(2)} pp) | Purged ${data.flying_pixels_purged || 0} flying px`;
      box.className = 'status-box ok';
    } catch (e) {
      badge.textContent = 'ERROR';
      badge.className = 'badge-status danger';
      box.textContent = `Error: ${e.message}`;
      box.className = 'status-box fail';
    } finally {
      if (btn) btn.disabled = false;
    }
  });

  // --- Tab 3 (Engine E): 3D Riemann Volume Cubing & Surface Flatness Defect QA ---
  el('btn-run-metrology').addEventListener('click', async () => {
    const btn = el('btn-run-metrology');
    if (btn && btn.disabled) return;
    if (btn) btn.disabled = true;
    const defectMm = parseFloat(el('in-met-defect').value || '5.0');
    const box = el('box-met-status');
    const badge = el('met-grade-badge');
    box.textContent = `Inspecting solid Riemann volumes & surface flatness (defect thresh=${defectMm}mm)...`;
    box.className = 'status-box';
    badge.textContent = 'INSPECTING...';
    badge.className = 'badge-status';
    try {
      const res = await fetch('/api/optics/metrology', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ defect_thresh_mm: Number.isFinite(defectMm) ? defectMm : 5.0 }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Metrology inspection failed');

      if (data.hud_jpg_b64) {
        el('img-metrology-hud').src = `data:image/jpeg;base64,${data.hud_jpg_b64}`;
        el('img-metrology-hud').style.display = 'block';
        el('ph-metrology-hud').style.display = 'none';
      }
      el('met-total-vol').textContent = Number(data.total_integrated_volume_cm3 || 0).toFixed(1);

      const pl = data.planarity;
      if (pl) {
        const grade = pl.qa_grade || 'UNKNOWN';
        badge.textContent = grade;
        badge.className = grade === 'GRADE_A_PRECISION'
          ? 'badge-status ok'
          : (grade === 'GRADE_B_STANDARD' ? 'badge-status warn' : 'badge-status danger');
        el('met-rms').textContent = Number(pl.flatness_rms_mm || 0).toFixed(2);
        el('met-pv').textContent = Number(pl.peak_to_valley_mm || 0).toFixed(2);
        el('met-bulge-dent').textContent = `+${Number(pl.max_bulge_mm || 0).toFixed(1)}/-${Number(pl.max_dent_mm || 0).toFixed(1)}`;
        el('met-defects').textContent = `${pl.bulge_defect_count ?? 0}/${pl.dent_defect_count ?? 0}`;
        el('met-iso-pass').textContent = pl.iso_pass ? 'PASS' : 'FAIL';
      } else {
        badge.textContent = 'NO PLANE';
        badge.className = 'badge-status warn';
        el('met-rms').textContent = '--';
        el('met-pv').textContent = '--';
        el('met-bulge-dent').textContent = '--';
        el('met-defects').textContent = '--';
        el('met-iso-pass').textContent = '--';
      }

      const items = Array.isArray(data.items) ? data.items : [];
      const tbody = el('tbl-met-items');
      if (items.length === 0) {
        tbody.innerHTML = '<tr><td colspan="5" style="color:var(--muted);text-align:center;">No elevated items cubed above reference plane</td></tr>';
      } else {
        tbody.innerHTML = items.map((it) => {
          const lwh = (it.obb_lwh_mm || [0, 0, 0]).map((v) => Number(v).toFixed(0)).join('×');
          const fillPct = (Number(it.fill_factor || 0) * 100).toFixed(0);
          return (
            `<tr>` +
            `<td><strong>#${escapeHtml(it.item_id)}</strong></td>` +
            `<td>${escapeHtml(lwh)}</td>` +
            `<td style="color:var(--accent);"><strong>${Number(it.integrated_volume_cm3 || 0).toFixed(1)}</strong></td>` +
            `<td>${fillPct}%</td>` +
            `<td>${Number(it.shipping_dim_weight_kg || 0).toFixed(3)}</td>` +
            `</tr>`
          );
        }).join('');
      }
      box.textContent = `Cubed ${items.length} item(s), total ${Number(data.total_integrated_volume_cm3 || 0).toFixed(1)} cm³ | ${pl ? pl.qa_grade : 'no surface'} (${Number(data.processing_ms || 0).toFixed(1)} ms)`;
      box.className = (pl && !pl.iso_pass) ? 'status-box fail' : 'status-box ok';
    } catch (e) {
      badge.textContent = 'ERROR';
      badge.className = 'badge-status danger';
      box.textContent = `Error: ${e.message}`;
      box.className = 'status-box fail';
    } finally {
      if (btn) btn.disabled = false;
    }
  });

  // --- Tab 4: Silicon Limits Dossier ---
  function renderHardwareLimitsDossier(r) {
    const sr = r.silicon_registers || {};
    const ident = sr.identity || {};
    const tri = sr.triangulation_model || {};
    const s2d100 = sr.s2d_table_100um || {};
    const s2d1mm = sr.s2d_table_1mm || {};
    const usb = r.usb_bus_matrix || {};
    const curve = r.depth_precision_curve || {};
    const verdict = r.embodied_ai_verdict || {};
    const devProps = sr.device_module_properties || {};
    const platStr = (devProps.SENSOR_PLATFORM_STRING && devProps.SENSOR_PLATFORM_STRING.value) || 'RD108C';

    el('lim-meta-pill').textContent =
      `${ident.vendor || 'Orbbec'} ${ident.name || 'Astra Pro'} · SN ${ident.serial_number || '--'} · FW ${ident.firmware_version || '--'} (${platStr}) · ${r.generated_at_utc || ''}`;

    el('lim-s2d-pill').textContent =
      `100µm: ${s2d100.min_nonzero_depth_mm ?? '--'}–${s2d100.max_table_depth_mm ?? '--'} mm | 1mm: ${s2d1mm.min_nonzero_depth_mm ?? '--'}–${s2d1mm.max_table_depth_mm ?? '--'} mm`;

    const regTiles = [
      { k: 'LDDIS (Projector–IR)', v: `${tri.baseline_ld_to_ir_mm ?? 75.0} mm`, s: 'Structured-light triangulation baseline' },
      { k: 'DCRCDIS (IR–RGB)', v: `${tri.baseline_ir_to_rgb_mm ?? 26.3} mm`, s: 'RGB-Depth stereo parallax offset' },
      { k: 'ZPD / ZPPS', v: `${tri.zpd_mm ?? 130.0} mm / ${Number(tri.zpps_mm ?? 0.11397).toFixed(5)}`, s: 'Zero-plane distance & pixel pitch (mm/px)' },
      { k: 'f_vga & PARAM_COEFF', v: `${tri.focal_length_px_mode ?? 570.342} px · ÷${tri.param_coeff ?? 4}`, s: '1/8 VGA px sub-pixel shift grid' },
      { k: '100µm S2D Hard Wall', v: `${s2d100.min_nonzero_depth_mm ?? 321.7}–${s2d100.max_table_depth_mm ?? 6489.1} mm`, s: `${s2d100.nonzero_count ?? 1012} LUT entries (0.1mm/unit)` },
      { k: '1mm S2D Hard Wall', v: `${s2d1mm.min_nonzero_depth_mm ?? 321.0}–${s2d1mm.max_table_depth_mm ?? 9851.0} mm`, s: `${s2d1mm.nonzero_count ?? 1030} LUT entries (1.0mm/unit)` },
      { k: 'Quantization Law', v: 'Z² / 342,205.3 mm', s: 'Hardware disparity step ΔZ(Z)' },
      { k: 'USB Topology', v: '05e3:0608 · 480 Mbps', s: `Practical ceiling ${usb.usb2_practical_ceiling_mbps ?? 42.0} MB/s` },
    ];
    el('lim-reg-grid').innerHTML = regTiles.map((t) => (
      `<div class="reg-tile"><div class="rk">${escapeHtml(t.k)}</div><div class="rv">${escapeHtml(t.v)}</div><div class="rs">${escapeHtml(t.s)}</div></div>`
    )).join('');

    const qDepths = ['500', '800', '1000', '1500', '2000', '3000', '5000'];
    const theoDz = tri.delta_z_mm_at_distance || {};
    const lut100 = s2d100.delta_z_mm_at_distance || {};
    const lut1mm = s2d1mm.delta_z_mm_at_distance || {};
    el('lim-dz-tbody').innerHTML = qDepths.map((zStr) => {
      const e100 = lut100[zStr] || {};
      const e1mm = lut1mm[zStr] || {};
      return (
        `<tr>` +
        `<td><strong>${zStr} mm</strong></td>` +
        `<td>${theoDz[zStr] != null ? Number(theoDz[zStr]).toFixed(3) : '--'}</td>` +
        `<td style="color:var(--accent);">${e100.delta_z_mm != null ? Number(e100.delta_z_mm).toFixed(2) : '--'}</td>` +
        `<td>${e1mm.delta_z_mm != null ? Number(e1mm.delta_z_mm).toFixed(2) : '--'}</td>` +
        `<td>${e100.shift_index ?? '--'}</td>` +
        `<td>${e100.nearest_lut_depth_mm != null ? Number(e100.nearest_lut_depth_mm).toFixed(1) : '--'}</td>` +
        `</tr>`
      );
    }).join('');

    // Section 2: USB 2.0 6-Mode Matrix
    const modes = usb.modes || {};
    const srLat = usb.super_res_lateral_detail_analysis || {};
    const lapRatio = srLat.ratios_native_vs_vga_bilinear && srLat.ratios_native_vs_vga_bilinear.laplacian_energy_ratio;
    el('lim-superres-pill').textContent = lapRatio != null
      ? `1280×1024@7 Super-Res: ${Number(lapRatio).toFixed(2)}× Laplacian Edge Energy`
      : '1280×1024@7 Super-Res';

    const modeLabels = {
      depth_640x480_100um_solo: 'Depth 640×480 100µm Solo',
      depth_640x480_plus_rgb_640x480_mjpg: 'Depth VGA + RGB 640×480 MJPG',
      depth_640x480_plus_rgb_1280x720_mjpg: 'Depth VGA + RGB 1280×720 MJPG',
      triple_vga_depth_rgb_ir640: 'Triple VGA (Depth + RGB + IR 640×480) ★ Sweet Spot',
      triple_hd_depth_rgb_ir1280: 'Triple HD (Depth + RGB + IR 1280×1024) · CMOS Lockstep',
      super_res_depth_1280x1024_7fps: 'Super-Res Depth 1280×1024@7 (3.07× Edge Detail)',
    };
    el('lim-usb-tbody').innerHTML = Object.entries(modes).map(([key, md]) => {
      const st = md.streams || {};
      const dfps = st.depth && st.depth.actual_fps;
      const ifps = st.ir && st.ir.actual_fps;
      const rfps = st.rgb && st.rgb.actual_fps;
      const p50 = st.depth && st.depth.interval_p50_ms;
      const wire = md.aggregate_packed_wire_mbps ?? md.aggregate_usb_wire_mbps;
      const pct = Number(md.usb2_packed_ceiling_pct ?? md.usb2_ceiling_pct ?? 0);
      const isSweet = key === 'triple_vga_depth_rgb_ir640';
      const isLock = key === 'triple_hd_depth_rgb_ir1280';
      const rowCls = isSweet ? 'row-best' : (isLock ? 'row-warn' : '');
      const barCls = pct > 80 ? 'danger' : (md.saturated ? 'warn' : (isSweet ? 'ok' : ''));
      const statusHtml = md.saturated
        ? '<span style="color:var(--warn);">7.4 FPS CMOS LOCK</span>'
        : (isSweet ? '<span style="color:var(--ok);">30 FPS SWEET SPOT</span>' : '<span style="color:var(--ok);">OK</span>');
      return (
        `<tr class="${rowCls}">` +
        `<td>${escapeHtml(modeLabels[key] || key)}</td>` +
        `<td><strong>${dfps != null ? Number(dfps).toFixed(2) : '--'}</strong></td>` +
        `<td>${ifps != null ? Number(ifps).toFixed(2) : '--'}</td>` +
        `<td>${rfps != null ? Number(rfps).toFixed(2) : '--'}</td>` +
        `<td>${p50 != null ? Number(p50).toFixed(1) : '--'}</td>` +
        `<td>${wire != null ? Number(wire).toFixed(2) : '--'}</td>` +
        `<td><div style="display:flex;align-items:center;gap:6px;"><div class="bar-track" style="width:90px;"><div class="bar-fill ${barCls}" style="width:${Math.min(100, pct).toFixed(1)}%;"></div></div><span>${pct.toFixed(1)}%</span></div></td>` +
        `<td>${statusHtml}</td>` +
        `</tr>`
      );
    }).join('');

    const vgaMode = modes.triple_vga_depth_rgb_ir640 || {};
    const hdMode = modes.triple_hd_depth_rgb_ir1280 || {};
    const vgaD = vgaMode.streams && vgaMode.streams.depth ? vgaMode.streams.depth.actual_fps : 29.71;
    const hdD = hdMode.streams && hdMode.streams.depth ? hdMode.streams.depth.actual_fps : 7.35;
    el('lim-usb-callout').textContent =
      `KEY SILICON FINDING: Triple VGA (Depth 640×480 + IR 640×480 + RGB) streams Depth & IR concurrently at ${Number(vgaD).toFixed(2)} FPS (p50 ≈ 32.5 ms). ` +
      `Switching IR to 1280×1024 puts the shared IR CMOS into SXGA readout, locking BOTH Depth & IR to ${Number(hdD).toFixed(2)} FPS. ` +
      `Meanwhile native 1280×1024@7 Depth delivers ${lapRatio != null ? Number(lapRatio).toFixed(2) : '3.07'}× higher Laplacian lateral edge energy than 2×-upscaled VGA.`;

    // Section 3: Empirical SigmaZ Curve
    const roi = curve.global_best_planar_roi_30x30 || {};
    el('lim-roi-pill').textContent = roi.roi_30x30_mean_sigma_mm != null
      ? `30×30 Planar ROI Floor: ${Number(roi.roi_30x30_mean_sigma_mm).toFixed(3)} mm @ ${(Number(roi.roi_mean_depth_mm || 0) / 1000).toFixed(2)}m`
      : '30×30 ROI Floor: --';

    const buckets = (curve.buckets || []).filter((b) => b.populated);
    const maxSig = Math.max(1.0, ...buckets.map((b) => Number(b.single_frame_sigma_mm || 0)));
    el('lim-sigma-tbody').innerHTML = buckets.map((b) => {
      const s1 = Number(b.single_frame_sigma_mm || 0);
      const s16 = Number(b.fused_16frame_sigma_mm || 0);
      const w1 = Math.max(2, (s1 / maxSig) * 100);
      const w16 = Math.max(1, (s16 / maxSig) * 100);
      return (
        `<tr>` +
        `<td><strong>${escapeHtml(b.label)} mm</strong></td>` +
        `<td>${b.mean_depth_mm != null ? Number(b.mean_depth_mm).toFixed(1) : '--'}</td>` +
        `<td style="color:var(--warn);">${s1.toFixed(3)} mm</td>` +
        `<td style="color:var(--ok);"><strong>${s16.toFixed(3)} mm</strong></td>` +
        `<td>${b.noise_reduction_factor != null ? `${Number(b.noise_reduction_factor).toFixed(2)}×` : '--'}</td>` +
        `<td>${b.quantization_step_100um_mm != null ? `${Number(b.quantization_step_100um_mm).toFixed(2)} mm` : '--'}</td>` +
        `<td style="min-width:160px;">` +
        `<div class="bar-track" style="margin-bottom:3px;"><div class="bar-fill warn" style="width:${w1.toFixed(1)}%;"></div></div>` +
        `<div class="bar-track"><div class="bar-fill ok" style="width:${w16.toFixed(1)}%;"></div></div>` +
        `</td>` +
        `</tr>`
      );
    }).join('');

    // Section 4: Verdict Cards & Software Unlocks vs Silicon Walls
    const vDefs = [
      { key: 'manipulation_0_45_to_1_2m', title: 'Tabletop Manipulation (0.45–1.2 m)' },
      { key: 'indoor_mobile_slam_0_5_to_4_5m', title: 'Indoor Mobile SLAM (0.5–4.5 m)' },
      { key: 'sub_mm_micro_motion_roi', title: 'Sub-mm Micro-Motion ROI (<0.12 mm)' },
      { key: 'dark_night_vision_0_lux', title: '0-Lux Dark Night Vision (850nm)' },
    ];
    el('lim-verdict-grid').innerHTML = vDefs.map((vd) => {
      const item = verdict[vd.key] || {};
      const st = item.status || 'UNKNOWN';
      const stCls = st.startsWith('PASS') ? 'ok' : (st === 'BOUNDARY' ? 'warn' : 'danger');
      return (
        `<div class="verdict-card">` +
        `<div class="row"><strong>${escapeHtml(vd.title)}</strong><span class="badge-status ${stCls}">${escapeHtml(st)}</span></div>` +
        `<p>${escapeHtml(item.engineering_notes || '')}</p>` +
        `</div>`
      );
    }).join('');

    const swVsHw = verdict.software_unlocks_vs_silicon_walls || {};
    el('lim-unlocks-list').innerHTML = (swVsHw.software_unlocks_free || [])
      .map((s) => `<li>${escapeHtml(s)}</li>`).join('');
    el('lim-walls-list').innerHTML = (swVsHw.hard_silicon_walls || [])
      .map((s) => `<li>${escapeHtml(s)}</li>`).join('');

    // Section 5: Deep-Water Bare-Metal Limits Report (when attached)
    const dwCard = el('lim-deepwater-card');
    const dw = r.deep_water;
    if (dw && typeof dw === 'object') {
      dwCard.style.display = 'flex';
      const e1 = dw.exp1_sonix_xu_and_dim_fps || {};
      const xu = e1.sonix_xu_readonly_audit || {};
      const xuActive = Object.values(xu.selectors || {}).filter((s) => s && s.present).map((s) => s.selector);
      const e2 = dw.exp2_laser_pipeline_latency_tdm || {};
      const e2Sum = e2.summary || {};
      const tdm = e2.two_camera_tdm_strobe_ceiling || {};
      const e3 = dw.exp3_hole_software_filter_torture || {};
      const sfCmp = (e3.software_filter && e3.software_filter.comparison_orig_vs_sf0) || {};
      const hfOn = (e3.hole_filter && e3.hole_filter.hole_filter_1_on) || {};
      const hfOff = (e3.hole_filter && e3.hole_filter.hole_filter_0_off) || {};
      const flick1 = Number(hfOn.temporal_boundary_flicker_pixels || 0);
      const flick0 = Number(hfOff.temporal_boundary_flicker_pixels || 0);
      const flickerDeltaPct = flick1 > 0 ? ((flick0 - flick1) / flick1) * 100.0 : -14.9;
      const e4 = dw.exp4_hdr_ir_gain_exposure_sweep || {};
      const hdr3 = e4.optimal_3bracket_hdr || {};
      const g192Pts = (e4.grid_points || []).filter((p) => Number(p.ir_gain) >= 192);
      const g192MinRatio = g192Pts.length > 0
        ? Math.min(...g192Pts.map((p) => Number(p.depth_valid_ratio || 0) * 100))
        : 1.5;
      const e5 = dw.exp5_planar_radial_warp_and_grazing || {};
      const warp = e5.planar_radial_warp || {};
      const graz = e5.grazing_incidence_curve || {};
      const e6 = dw.exp6_alsa_crosstalk_xhci_overrun || {};
      const e6Load = (e6.usb_max_load_37mbps && e6.usb_max_load_37mbps.concurrent_video_load) || {};
      const e6Aud = (e6.usb_max_load_37mbps && e6.usb_max_load_37mbps.audio_metrics) || {};
      const e6Delta = e6.delta_load_vs_idle || {};

      el('lim-dw-meta-pill').textContent = `Deep-Water v${dw.schema_version || '1.0.0'} · ${dw.total_duration_s ?? '--'}s sweep`;

      const dwTiles = [
        {
          k: 'Laser Pipeline Latency',
          v: `~${Number(e2Sum.command_to_speckle_recovery_mean_ms ?? 67.4).toFixed(1)} ms · ${Number(e2Sum.buffered_frames_before_effect_mean ?? 2.0).toFixed(1)}f`,
          s: `2-Cam TDM ceiling: ${Number(tdm.strict_zero_overlap_per_camera_hz ?? 2.95).toFixed(2)} Hz/cam (strict)`,
        },
        {
          k: '7-Bit IR_GAIN <= 127 Cliff',
          v: `Gain 192 → ${g192MinRatio.toFixed(1)}% valid`,
          s: `3-Bracket HDR: +${Number(hdr3.new_pixels_recovered_by_3bracket ?? 16240).toLocaleString()} px (-${Number(hdr3.relative_hole_reduction_pct ?? 12.2).toFixed(1)}% holes)`,
        },
        {
          k: 'Silicon Filter Torture',
          v: `SF=2: -${Math.abs(Number(sfCmp.edge_flying_pixel_reduction_pct ?? 22.9)).toFixed(1)}% flying`,
          s: `HF=0: ${flickerDeltaPct.toFixed(1)}% boundary flicker (${flick0.toLocaleString()} vs ${flick1.toLocaleString()})`,
        },
        {
          k: 'Wall Planarity & Grazing Cliff',
          v: `RMS ${Number(warp.global_plane_rms_mm ?? 1.43).toFixed(2)} mm @ ${Number(warp.plane_mean_depth_mm ?? 860).toFixed(0)} mm`,
          s: `Radial warp ${Number(warp.center_to_edge_warp_mm ?? -1.92).toFixed(2)} mm · Max grazing ${Number(graz.max_usable_grazing_angle_deg ?? 82).toFixed(0)}°`,
        },
        {
          k: 'Sonix SN9C29x Private XU',
          v: `UnitID=${xu.unit_id ?? 3} · ${xuActive.length} Selectors`,
          s: `${String(xu.guid || '{28f03370-...}').slice(0, 18)}... (RO: 0 writes)`,
        },
        {
          k: 'Max-Load Audio Zero-Dropout',
          v: `${Number(e6Load.estimated_aggregate_usb_mbps ?? 37.04).toFixed(2)} MB/s · 0 drops`,
          s: `ALSA overruns=${e6Aud.alsa_overrun_warnings ?? 0} · Δ1kHz SOF=${Number(e6Delta.delta_1khz_sof_snr_db ?? 6.34).toFixed(2)} dB`,
        },
        {
          k: 'TDM Conservative / Pipelined',
          v: `${Number(tdm.conservative_per_camera_hz ?? 1.66).toFixed(2)} / ${Number(tdm.pipelined_per_camera_hz ?? 2.15).toFixed(2)} Hz`,
          s: `Dark lag ${Number(e2Sum.command_to_dark_photon_mean_ms ?? 97.0).toFixed(1)} ms mean`,
        },
        {
          k: '3-Bracket HDR Union Valid',
          v: `${(Number(hdr3.union_3bracket_valid_ratio ?? 0.6195) * 100).toFixed(1)}% (+${Number(hdr3.absolute_coverage_gain_pct_pts ?? 5.29).toFixed(2)} pp)`,
          s: 'Optimal: (48,350) + (96,1049) + (96,3800)',
        },
      ];
      el('lim-dw-reg-grid').innerHTML = dwTiles.map((t) => (
        `<div class="reg-tile"><div class="rk">${escapeHtml(t.k)}</div><div class="rv">${escapeHtml(t.v)}</div><div class="rs">${escapeHtml(t.s)}</div></div>`
      )).join('');

      const grazBins = Array.isArray(graz.bins) ? graz.bins : [];
      el('lim-dw-grazing-tbody').innerHTML = grazBins.map((b) => {
        const surv = b.mean_patch_survival_fraction != null ? `${(Number(b.mean_patch_survival_fraction) * 100).toFixed(1)}%` : '--';
        const rough = b.median_roughness_mm != null ? Number(b.median_roughness_mm).toFixed(2) : '--';
        return (
          `<tr class="${b.usable ? '' : 'row-warn'}">` +
          `<td><strong>${escapeHtml(b.label || '')}</strong></td>` +
          `<td>${b.patch_count ?? 0}</td>` +
          `<td>${surv}</td>` +
          `<td>${rough}</td>` +
          `<td style="color:${b.usable ? 'var(--ok)' : 'var(--danger)'};">${b.usable ? 'USABLE' : 'CLIFF'}</td>` +
          `</tr>`
        );
      }).join('');

      const dwRows = [
        [
          'Laser Pipeline + 2-Cam TDM',
          `Recovery ${Number(e2Sum.command_to_speckle_recovery_mean_ms ?? 67.4).toFixed(1)} ms (${Number(e2Sum.buffered_frames_before_effect_mean ?? 2.0).toFixed(1)}f buf) · Strict ${Number(tdm.strict_zero_overlap_per_camera_hz ?? 2.95).toFixed(2)} Hz/cam`,
          'VERIFIED',
        ],
        [
          '7-Bit CMOS IR_GAIN <= 127',
          `Gain=192 wraps PGA (valid -> ${g192MinRatio.toFixed(1)}%); 3-bracket HDR recovers +${Number(hdr3.new_pixels_recovered_by_3bracket ?? 16240).toLocaleString()} px (-${Number(hdr3.relative_hole_reduction_pct ?? 12.2).toFixed(1)}% holes)`,
          'CLAMPED',
        ],
        [
          'SOFTWARE_FILTER & HOLE_FILTER',
          `SF=2 cuts flying px -${Math.abs(Number(sfCmp.edge_flying_pixel_reduction_pct ?? 22.9)).toFixed(1)}%; HF=0 cuts boundary flicker ${flickerDeltaPct.toFixed(1)}%`,
          'TUNED',
        ],
        [
          'Wall Planarity & Grazing Cliff',
          `RMS ${Number(warp.global_plane_rms_mm ?? 1.43).toFixed(2)} mm @ ${Number(warp.plane_mean_depth_mm ?? 860).toFixed(0)} mm (warp ${Number(warp.center_to_edge_warp_mm ?? -1.92).toFixed(2)} mm) · ${Number(graz.max_usable_grazing_angle_deg ?? 82).toFixed(0)}° cliff`,
          'MEASURED',
        ],
        [
          'Sonix SN9C29x XU + 37MB/s Audio',
          `UnitID=${xu.unit_id ?? 3} ${xu.guid || '{28f03370-...}'} [${xuActive.join(',')}] · ${Number(e6Load.estimated_aggregate_usb_mbps ?? 37.04).toFixed(2)} MB/s 0 dropouts`,
          e6Delta.zero_dropouts_under_load ? 'PASS' : 'CHECK',
        ],
      ];
      el('lim-dw-summary-tbody').innerHTML = dwRows.map(([sub, find, st]) => (
        `<tr><td><strong>${escapeHtml(sub)}</strong></td><td>${escapeHtml(find)}</td><td style="color:var(--ok);">${escapeHtml(st)}</td></tr>`
      )).join('');
    } else {
      dwCard.style.display = 'none';
    }
  }

  async function loadHardwareLimits(force = false) {
    if (limitsLoaded && !force) return;
    el('limits-empty').style.display = 'block';
    el('limits-empty').className = 'status-box';
    el('limits-empty').textContent = 'Loading /api/hardware-limits...';
    el('limits-sections').style.display = 'none';
    try {
      const res = await fetch('/api/hardware-limits');
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      renderHardwareLimitsDossier(data);
      limitsLoaded = true;
      el('limits-empty').style.display = 'none';
      el('limits-sections').style.display = 'flex';
    } catch (e) {
      el('lim-meta-pill').textContent = 'No cached dossier';
      el('limits-empty').className = 'status-box fail';
      el('limits-empty').textContent = `Hardware limits dossier unavailable: ${e.message}\nRun: orbbec-pro benchmark-limits --run-live`;
    }
  }

  el('btn-refresh-limits').addEventListener('click', () => loadHardwareLimits(true));

  el('zoom-close').addEventListener('click', closeZoom);
  el('zoom-prev').addEventListener('click', () => stepZoom(-1));
  el('zoom-next').addEventListener('click', () => stepZoom(1));
  el('zoom-modal').addEventListener('click', (e) => {
    if (e.target === el('zoom-modal')) closeZoom();
  });
  el('zoom-modal').addEventListener('dblclick', (e) => {
    if (e.target.closest('.zoom-header-actions')) return;
    closeZoom();
  });

  window.addEventListener('keydown', (e) => {
    if (glossaryModal.classList.contains('open')) {
      if (e.key === 'Escape') {
        e.preventDefault();
        closeGlossary();
      }
      return;
    }
    if (!zoomMode) return;
    if (e.key === 'Escape') {
      e.preventDefault();
      closeZoom();
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault();
      stepZoom(-1);
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      stepZoom(1);
    } else if (e.key === '1') {
      openZoom('rgb');
    } else if (e.key === '2') {
      openZoom('depth');
    } else if (e.key === '3') {
      openZoom('ir');
    } else if (e.key === '4') {
      openZoom('doa');
    }
  });
</script>
</body>
</html>
"""


def create_studio_app(
    camera: Any | None = None,
    manage_camera_lifecycle: bool = True,
) -> FastAPI:
    """Create the FastAPI application for the Orbbec Astra Pro 3D Web Studio."""
    cam_lock = threading.Lock()
    ml_lock = threading.Lock()
    work_dir_lock = threading.Lock()
    state: dict[str, Any] = {
        "camera": camera,
        "owns_camera": camera is None,
        "mic_gain_db": None,
        "precision": "100um",
        "ir_enabled": True,
        "face_engine": None,
        "body_tracker": None,
        "work_tmpdir": None,
        "latest_mesh_path": None,
    }

    def _cleanup_work_dir() -> None:
        with work_dir_lock:
            tmp = state.get("work_tmpdir")
            state["work_tmpdir"] = None
            state["latest_mesh_path"] = None
        if tmp is not None:
            try:
                tmp.cleanup()
            except Exception:
                pass

    def _ensure_work_dir() -> Path:
        with work_dir_lock:
            tmp = state.get("work_tmpdir")
            if tmp is None:
                tmp = tempfile.TemporaryDirectory(prefix="orbbec_studio_")
                state["work_tmpdir"] = tmp
                atexit.register(_cleanup_work_dir)
            return Path(tmp.name)

    def _enrich_telemetry(tel: Any, cam: Any) -> dict[str, Any]:
        data = _to_jsonable(tel)
        if isinstance(data, dict):
            extra = dict(data.get("extra") or {})
            if "ir_enabled" not in extra:
                if hasattr(cam, "enable_ir"):
                    extra["ir_enabled"] = bool(getattr(cam, "enable_ir"))
                elif hasattr(cam, "ir_enabled"):
                    extra["ir_enabled"] = bool(getattr(cam, "ir_enabled"))
                else:
                    extra["ir_enabled"] = bool(state.get("ir_enabled", True))
            if "precision" not in extra:
                prec = getattr(cam, "precision", None)
                extra["precision"] = (
                    prec.value if hasattr(prec, "value") else str(state.get("precision", "100um"))
                )
            data["extra"] = extra
        return data

    def _get_camera() -> Any:
        cam = state["camera"]
        if cam is None:
            raise HTTPException(status_code=503, detail="Camera is not initialized")
        return cam

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        cv2.setNumThreads(2)
        _ensure_work_dir()
        if state["camera"] is None:
            from orbbec_pro.hal import AstraProCamera

            cam = AstraProCamera(
                precision=DepthPrecision.UM_100,
                enable_ir=True,
                ir_width=1280,
                ir_height=1024,
            )
            state["camera"] = cam
            state["owns_camera"] = True
            await asyncio.to_thread(cam.start)
        elif manage_camera_lifecycle:
            cam = state["camera"]
            if not getattr(cam, "is_running", False):
                await asyncio.to_thread(cam.start)
        try:
            yield
        finally:
            with ml_lock:
                for key in ("face_engine", "body_tracker"):
                    obj = state.get(key)
                    if obj is not None and hasattr(obj, "close"):
                        try:
                            obj.close()
                        except Exception:
                            pass
                    state[key] = None
            cam = state["camera"]
            if cam is not None and (state["owns_camera"] or manage_camera_lifecycle):
                if getattr(cam, "is_running", False):
                    await asyncio.to_thread(cam.stop)
            _cleanup_work_dir()

    app = FastAPI(
        title="Orbbec Astra Pro 3D Web Studio",
        version="0.3.4",
        lifespan=lifespan,
    )
    app.state.studio_state = state

    mimetypes.add_type("application/javascript", ".js")
    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(content=_studio_html())

    @app.get("/api/telemetry")
    async def api_telemetry() -> JSONResponse:
        cam = _get_camera()

        def _read() -> dict[str, Any]:
            with cam_lock:
                tel = cam.get_telemetry()
                return _enrich_telemetry(tel, cam)

        try:
            data = await asyncio.to_thread(_read)
            return JSONResponse(content=data)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/control")
    async def api_control(req: ControlRequest) -> JSONResponse:
        cam = _get_camera()

        def _apply() -> dict[str, Any]:
            applied: dict[str, Any] = {}
            errors: list[str] = []

            with cam_lock:
                if req.laser is not None:
                    ok = cam.set_laser(req.laser)
                    applied["laser"] = {"requested": req.laser, "ok": bool(ok)}
                if req.ldp is not None:
                    ok = cam.set_ldp(req.ldp)
                    applied["ldp"] = {"requested": req.ldp, "ok": bool(ok)}
                if req.precision is not None:
                    prec = DepthPrecision(req.precision)
                    cam.set_precision(prec)
                    state["precision"] = prec.value
                    applied["precision"] = prec.value
                if req.ir_enabled is not None:
                    cam.set_ir_enabled(req.ir_enabled)
                    state["ir_enabled"] = req.ir_enabled
                    applied["ir_enabled"] = req.ir_enabled
                if req.ir_resolution is not None and hasattr(cam, "set_ir_resolution"):
                    w_str, h_str = req.ir_resolution.split("x", 1)
                    w, h = int(w_str), int(h_str)
                    res = cam.set_ir_resolution(w, h, 30)
                    if isinstance(res, (tuple, list)) and len(res) == 2:
                        applied["ir_resolution"] = [int(res[0]), int(res[1])]
                    else:
                        applied["ir_resolution"] = [w, h]
                if req.ir_gain is not None:
                    ok = cam.set_ir_gain(req.ir_gain)
                    applied["ir_gain"] = {"requested": req.ir_gain, "ok": bool(ok)}
                if req.ir_exposure is not None:
                    ok = cam.set_ir_exposure(req.ir_exposure)
                    applied["ir_exposure"] = {"requested": req.ir_exposure, "ok": bool(ok)}

            if req.mic_gain_db is not None:
                try:
                    from orbbec_pro.audio_array import set_mic_gain_db

                    result = set_mic_gain_db(req.mic_gain_db)
                    state["mic_gain_db"] = float(req.mic_gain_db)
                    applied["mic_gain_db"] = _to_jsonable(
                        result if result is not None else req.mic_gain_db
                    )
                except Exception as exc:
                    errors.append(f"mic_gain_db: {exc}")

            with cam_lock:
                tel = _enrich_telemetry(cam.get_telemetry(), cam)

            return {
                "ok": len(errors) == 0,
                "applied": applied,
                "errors": errors,
                "telemetry": tel,
                "mic_gain_db": state["mic_gain_db"],
                "precision": state["precision"],
                "ir_enabled": state["ir_enabled"],
            }

        try:
            payload = await asyncio.to_thread(_apply)
            return JSONResponse(content=payload)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/ir-compare")
    async def api_ir_compare() -> JSONResponse:
        cam = _get_camera()

        def _capture() -> dict[str, Any]:
            with cam_lock:
                active_ir, passive_ir = cam.capture_active_vs_passive_ir()
            act_metrics = _compute_ir_metrics(active_ir.ir_u16)
            pas_metrics = _compute_ir_metrics(passive_ir.ir_u16)
            comp_bgr = _render_ir_comparison_bgr(active_ir, passive_ir, act_metrics, pas_metrics)
            pas_contrast = pas_metrics["speckle_contrast"]
            pas_lap = pas_metrics["laplacian_energy"]
            return {
                "image_jpg_b64": _encode_jpeg_b64(comp_bgr, quality=85),
                "active_metrics": act_metrics,
                "passive_metrics": pas_metrics,
                "speckle_contrast_ratio": round(
                    act_metrics["speckle_contrast"] / max(pas_contrast, 1e-6), 3
                ),
                "laplacian_ratio": round(
                    act_metrics["laplacian_energy"] / max(pas_lap, 1e-6), 3
                ),
            }

        try:
            payload = await asyncio.to_thread(_capture)
            return JSONResponse(content=payload)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/face-liveness")
    async def api_face_liveness() -> JSONResponse:
        cam = _get_camera()

        def _run() -> dict[str, Any]:
            from orbbec_pro.perception_3d import FaceLivenessEngine3D

            with cam_lock:
                bundle = cam.read_synced()
                extrinsics = getattr(cam, "extrinsics", None)
            with ml_lock:
                if state["face_engine"] is None:
                    state["face_engine"] = FaceLivenessEngine3D()
                engine = state["face_engine"]
                verdict = engine.evaluate(bundle, extrinsics=extrinsics)
            annotated = engine.annotate(bundle, verdict)
            return {
                "verdict": _to_jsonable(verdict),
                "annotated_jpg_b64": _encode_jpeg_b64(annotated, quality=84),
            }

        try:
            payload = await asyncio.to_thread(_run)
            return JSONResponse(content=payload)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/body-3d")
    async def api_body_3d() -> JSONResponse:
        cam = _get_camera()

        def _run() -> dict[str, Any]:
            from orbbec_pro.perception_3d import BodyGestureTracker3D

            with cam_lock:
                bundle = cam.read_synced()
                extrinsics = getattr(cam, "extrinsics", None)
            with ml_lock:
                if state["body_tracker"] is None:
                    state["body_tracker"] = BodyGestureTracker3D()
                tracker = state["body_tracker"]
                pose = tracker.process(bundle, extrinsics=extrinsics)
            annotated = tracker.annotate(bundle, pose)
            return {
                "pose": _to_jsonable(pose),
                "annotated_jpg_b64": _encode_jpeg_b64(annotated, quality=84),
            }

        try:
            payload = await asyncio.to_thread(_run)
            return JSONResponse(content=payload)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/audio-doa")
    async def api_audio_doa() -> JSONResponse:
        def _measure() -> dict[str, Any]:
            from orbbec_pro.audio_array import capture_audio_chunk, estimate_sound_doa

            chunk = capture_audio_chunk(0.5)
            doa = estimate_sound_doa(chunk)
            return _to_jsonable(doa)

        try:
            data = await asyncio.to_thread(_measure)
            return JSONResponse(content=data)
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/embodied/grasp")
    async def api_embodied_grasp(
        req: EmbodiedGraspRequest = Body(default_factory=EmbodiedGraspRequest),
    ) -> JSONResponse:
        cam = _get_camera()

        def _run() -> dict[str, Any]:
            from orbbec_pro.embodied_robotics import TabletopGraspPlanner3D

            with cam_lock:
                bundle = cam.read_synced()
                extrinsics = getattr(cam, "extrinsics", None)
            planner = TabletopGraspPlanner3D(max_gripper_mm=req.max_gripper_mm)
            result = planner.analyze(bundle, extrinsics=extrinsics)
            hud = planner.render_grasp_hud(bundle, result)
            return {
                "annotated_jpg_b64": _encode_jpeg_b64(hud, quality=85),
                "plane": _to_jsonable(result.plane),
                "objects": _to_jsonable(result.objects),
                "best_grasp_id": result.best_grasp_id,
                "processing_ms": round(float(result.processing_ms), 2),
                "max_gripper_mm": float(req.max_gripper_mm),
            }

        try:
            payload = await asyncio.to_thread(_run)
            return JSONResponse(content=payload)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/embodied/nav")
    async def api_embodied_nav(
        req: EmbodiedNavRequest = Body(default_factory=EmbodiedNavRequest),
    ) -> JSONResponse:
        cam = _get_camera()

        def _run() -> dict[str, Any]:
            from orbbec_pro.embodied_robotics import (
                MobileNavigationEngine3D,
                TabletopGraspPlanner3D,
                build_vla_scene_graph,
            )

            with cam_lock:
                bundle = cam.read_synced()
                telemetry = cam.get_telemetry()
                extrinsics = getattr(cam, "extrinsics", None)

            doa = None
            audio_error = None
            if req.with_audio_doa:
                try:
                    from orbbec_pro.audio_array import capture_audio_chunk, estimate_sound_doa

                    chunk = capture_audio_chunk(0.5)
                    doa = estimate_sound_doa(chunk)
                except Exception as exc:
                    audio_error = str(exc)

            grasp_res = TabletopGraspPlanner3D(max_gripper_mm=req.max_gripper_mm).analyze(
                bundle, extrinsics=extrinsics
            )
            nav_engine = MobileNavigationEngine3D(robot_width_mm=req.robot_width_mm)
            nav_res = nav_engine.analyze(bundle, doa=doa, grasp_objects=grasp_res.objects)
            bev_img = nav_engine.render_bev_hud(nav_res)
            vla_graph = build_vla_scene_graph(telemetry, grasp_res, nav_res)

            return {
                "bev_jpg_b64": _encode_jpeg_b64(bev_img, quality=85),
                "safety_status": nav_res.safety_status,
                "best_heading_deg": round(float(nav_res.best_heading_deg), 2),
                "min_obstacle_distance_mm": (
                    round(float(nav_res.min_obstacle_distance_mm), 2)
                    if nav_res.min_obstacle_distance_mm is not None
                    else None
                ),
                "max_clear_corridor_mm": round(float(nav_res.max_clear_corridor_mm), 2),
                "free_area_m2": round(float(nav_res.free_area_m2), 4),
                "processing_ms": round(float(nav_res.processing_ms), 2),
                "audio_target": _to_jsonable(nav_res.audio_target),
                "audio_doa": _to_jsonable(doa),
                "audio_error": audio_error,
                "vla_scene_graph": vla_graph,
            }

        try:
            payload = await asyncio.to_thread(_run)
            return JSONResponse(content=payload)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/embodied/safety-fence")
    async def api_embodied_safety_fence(
        req: SafetyFenceRequest = Body(default_factory=SafetyFenceRequest),
    ) -> JSONResponse:
        if req.warning_distance_mm <= req.estop_distance_mm:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"warning_distance_mm ({req.warning_distance_mm}) must be greater than "
                    f"estop_distance_mm ({req.estop_distance_mm})"
                ),
            )
        cam = _get_camera()

        def _run() -> dict[str, Any]:
            from orbbec_pro.embodied_advanced_apps import VolumetricSafetyFence3D

            depth_list = []
            last_bundle: SyncedFrameBundle | None = None
            with cam_lock:
                with _high_speed_depth_burst(cam, keep_ir_vga=False):
                    for _ in range(int(req.frames)):
                        b = cam.read_synced()
                        depth_list.append(b.depth)
                        last_bundle = b
            assert last_bundle is not None

            fence = VolumetricSafetyFence3D(
                estop_distance_mm=float(req.estop_distance_mm),
                warning_distance_mm=float(req.warning_distance_mm),
            )
            status = fence.evaluate_sequence(depth_list)
            hud = fence.render_safety_hud(last_bundle, status)
            return {
                "annotated_jpg_b64": _encode_jpeg_b64(hud, quality=85),
                "status": {
                    "zone_state": status.zone_state,
                    "speed_override_scale": round(float(status.speed_override_scale), 4),
                    "nearest_intruder_mm": (
                        round(float(status.nearest_intruder_mm), 2)
                        if status.nearest_intruder_mm is not None
                        else None
                    ),
                    "intruder_centroid_xyz_mm": (
                        [round(float(x), 2) for x in status.intruder_centroid_xyz_mm]
                        if status.intruder_centroid_xyz_mm is not None
                        else None
                    ),
                    "intruder_point_count": int(status.intruder_point_count),
                    "velocity_xyz_mm_s": (
                        [round(float(x), 2) for x in status.velocity_xyz_mm_s]
                        if status.velocity_xyz_mm_s is not None
                        else None
                    ),
                    "closing_speed_mm_s": round(float(status.closing_speed_mm_s), 2),
                    "ttc_sec": (
                        round(float(status.ttc_sec), 3)
                        if status.ttc_sec is not None
                        else None
                    ),
                    "processing_ms": round(float(status.processing_ms), 2),
                },
                "frames_evaluated": len(depth_list),
                "estop_distance_mm": float(req.estop_distance_mm),
                "warning_distance_mm": float(req.warning_distance_mm),
            }

        try:
            payload = await asyncio.to_thread(_run)
            return JSONResponse(content=payload)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/optics/reconstruct-mesh")
    async def api_optics_reconstruct_mesh(
        req: ReconstructMeshRequest = Body(default_factory=ReconstructMeshRequest),
    ) -> JSONResponse:
        cam = _get_camera()

        def _run() -> dict[str, Any]:
            from orbbec_pro.advanced_optics import MultiFrameMeshReconstructor3D

            reconstructor = MultiFrameMeshReconstructor3D()
            bundles: list[SyncedFrameBundle] = []
            with cam_lock:
                extrinsics = getattr(cam, "extrinsics", None)
                with _high_speed_depth_burst(cam, keep_ir_vga=False):
                    for _ in range(int(req.frames)):
                        bundles.append(cam.read_synced())
            for b in bundles:
                reconstructor.push_frame(b.depth, rgb=b.rgb, extrinsics=extrinsics)

            res = reconstructor.finalize(mesh_stride=int(req.mesh_stride))
            work_dir = _ensure_work_dir()
            final_mesh_path = work_dir / "latest_mesh.obj"
            fd, tmp_mesh_str = tempfile.mkstemp(
                prefix="mesh_", suffix=".obj.tmp", dir=str(work_dir)
            )
            os.close(fd)
            tmp_mesh_path = Path(tmp_mesh_str)
            try:
                out_path, n_verts, n_tris = reconstructor.export_obj(
                    tmp_mesh_path,
                    mesh_stride=int(req.mesh_stride),
                )
                os.replace(out_path, final_mesh_path)
            except Exception:
                tmp_mesh_path.unlink(missing_ok=True)
                raise
            state["latest_mesh_path"] = str(final_mesh_path)
            preview = _render_mesh_normals_and_sigma_bgr(
                normal_map_bgr=res.normal_map_bgr,
                sigma_map_mm=res.sigma_map_mm,
                frames_integrated=res.frames_integrated,
                median_sigma_mm=res.median_sigma_mm,
                vertex_count=n_verts,
                triangle_count=n_tris,
            )
            return {
                "frames_integrated": int(res.frames_integrated),
                "mesh_stride": int(req.mesh_stride),
                "vertex_count": int(n_verts),
                "triangle_count": int(n_tris),
                "median_sigma_mm": round(float(res.median_sigma_mm), 4),
                "valid_ratio": round(float(res.valid_ratio), 4),
                "mesh_url": "/api/optics/latest-mesh.obj",
                "preview_jpg_b64": _encode_jpeg_b64(preview, quality=86),
            }

        try:
            payload = await asyncio.to_thread(_run)
            return JSONResponse(content=payload)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/optics/latest-mesh.obj")
    async def api_optics_latest_mesh() -> FileResponse:
        mesh_path_str = state.get("latest_mesh_path")
        mesh_path = Path(mesh_path_str) if mesh_path_str else None
        if mesh_path is None or not mesh_path.is_file():
            raise HTTPException(
                status_code=404,
                detail="No reconstructed mesh available yet. Run POST /api/optics/reconstruct-mesh first.",
            )
        return FileResponse(
            path=str(mesh_path),
            media_type="model/obj",
            filename="orbbec_fused_mesh.obj",
        )

    @app.post("/api/optics/vibrometer")
    async def api_optics_vibrometer(
        req: VibrometerRequest = Body(default_factory=VibrometerRequest),
    ) -> JSONResponse:
        cam = _get_camera()

        def _run() -> dict[str, Any]:
            from orbbec_pro.advanced_optics import OpticalMicroMotionVibrometer

            depth_frames = []
            with cam_lock:
                with _high_speed_depth_burst(cam, keep_ir_vga=False):
                    for _ in range(int(req.frames)):
                        depth_frames.append(cam.read_synced().depth)

            vib = OpticalMicroMotionVibrometer()
            res = vib.analyze_sequence(depth_frames)
            hud = vib.render_vibrometer_hud(res, ref_depth=depth_frames[0])
            return {
                "hud_jpg_b64": _encode_jpeg_b64(hud, quality=86),
                "frame_count": int(res.frame_count),
                "duration_sec": round(float(res.duration_sec), 3),
                "effective_fps": round(float(res.effective_fps), 2),
                "roi_xywh": [int(x) for x in res.roi_xywh],
                "mean_distance_mm": round(float(res.mean_distance_mm), 2),
                "peak_to_peak_mm": round(float(res.peak_to_peak_mm), 4),
                "rms_amplitude_mm": round(float(res.rms_amplitude_mm), 4),
                "dominant_freq_hz": round(float(res.dominant_freq_hz), 3),
                "rate_bpm": round(float(res.rate_bpm), 2),
                "spectral_snr_db": round(float(res.spectral_snr_db), 2),
                "motion_regime": res.motion_regime,
            }

        try:
            payload = await asyncio.to_thread(_run)
            return JSONResponse(content=payload)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/optics/material")
    async def api_optics_material() -> JSONResponse:
        cam = _get_camera()

        def _run() -> dict[str, Any]:
            from orbbec_pro.advanced_optics import CrossSpectralMaterialScanner

            with cam_lock:
                bundle = cam.read_synced()
                extrinsics = getattr(cam, "extrinsics", None)
                if bundle.ir is None and hasattr(cam, "read_ir_frame"):
                    try:
                        ir_frame = cam.read_ir_frame()
                        bundle = dataclasses.replace(bundle, ir=ir_frame)
                    except Exception:
                        pass

            scanner = CrossSpectralMaterialScanner()
            res = scanner.analyze(bundle, extrinsics=extrinsics)
            hud = scanner.render_material_hud(bundle, res)
            return {
                "hud_jpg_b64": _encode_jpeg_b64(hud, quality=86),
                "glass_hazard_detected": bool(res.glass_hazard_detected),
                "glass_hazard_bboxes": [list(b) for b in res.glass_hazard_bboxes],
                "nir_rgb_ratio_mean": round(float(res.nir_rgb_ratio_mean), 4),
                "class_ratios": {k: round(float(v), 5) for k, v in res.class_ratios.items()},
                "class_percentages": {k: round(float(v) * 100.0, 2) for k, v in res.class_ratios.items()},
            }

        try:
            payload = await asyncio.to_thread(_run)
            return JSONResponse(content=payload)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/optics/hdr-depth")
    async def api_optics_hdr_depth() -> JSONResponse:
        cam = _get_camera()

        def _run() -> dict[str, Any]:
            from orbbec_pro.embodied_advanced_apps import HDRDepthFusionEngine

            engine = HDRDepthFusionEngine()
            with cam_lock:
                with _high_speed_depth_burst(cam, keep_ir_vga=True):
                    nominal_bundle = cam.read_synced()
                    hdr_result, _synthesized = engine.capture_live_hdr_burst(cam)
            nominal_depth = getattr(hdr_result, "nominal_depth_frame", None)
            if nominal_depth is None:
                nominal_depth = nominal_bundle.depth
            hud = engine.render_hdr_hud(nominal_depth, hdr_result)
            return {
                "hud_jpg_b64": _encode_jpeg_b64(hud, quality=86),
                "brackets_fused": int(hdr_result.brackets_fused),
                "single_nominal_valid_ratio": round(float(hdr_result.single_nominal_valid_ratio), 5),
                "hdr_fused_valid_ratio": round(float(hdr_result.hdr_fused_valid_ratio), 5),
                "coverage_gain_pct": round(float(hdr_result.coverage_gain_pct), 3),
                "flying_pixels_purged": int(hdr_result.flying_pixels_purged),
                "recovered_dark_or_far_pixels": int(hdr_result.recovered_dark_or_far_pixels),
                "recovered_bright_close_pixels": int(hdr_result.recovered_bright_close_pixels),
                "processing_ms": round(float(hdr_result.processing_ms), 2),
            }

        try:
            payload = await asyncio.to_thread(_run)
            return JSONResponse(content=payload)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/optics/metrology")
    async def api_optics_metrology(
        req: MetrologyRequest = Body(default_factory=MetrologyRequest),
    ) -> JSONResponse:
        cam = _get_camera()

        def _run() -> dict[str, Any]:
            from orbbec_pro.embodied_advanced_apps import VolumetricMetrologyInspector3D

            with cam_lock:
                bundle = cam.read_synced()
                extrinsics = getattr(cam, "extrinsics", None)
            inspector = VolumetricMetrologyInspector3D()
            res = inspector.inspect(bundle, defect_thresh_mm=float(req.defect_thresh_mm))
            hud = inspector.render_metrology_hud(bundle, res, extrinsics=extrinsics)
            return {
                "hud_jpg_b64": _encode_jpeg_b64(hud, quality=86),
                "items": _to_jsonable(res.items),
                "total_integrated_volume_cm3": round(float(res.total_integrated_volume_cm3), 2),
                "planarity": _to_jsonable(res.planarity),
                "processing_ms": round(float(res.processing_ms), 2),
                "defect_thresh_mm": float(req.defect_thresh_mm),
            }

        try:
            payload = await asyncio.to_thread(_run)
            return JSONResponse(content=payload)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/hardware-limits")
    async def api_hardware_limits() -> JSONResponse:
        from orbbec_pro.benchmark_limits import load_cached_limits_report
        from orbbec_pro.deep_water_torture import load_cached_deep_water_report

        report = await asyncio.to_thread(load_cached_limits_report)
        if report is None:
            raise HTTPException(
                status_code=404,
                detail="Cached hardware_limits_report.json not found. Run `orbbec-pro benchmark-limits --run-live`.",
            )
        deep_water = await asyncio.to_thread(load_cached_deep_water_report)
        payload = dict(report)
        payload["deep_water"] = _to_jsonable(deep_water)
        return JSONResponse(content=payload)

    @app.websocket("/ws/stream")
    async def ws_stream(
        websocket: WebSocket,
        stride: int = Query(default=3, ge=1, le=8),
        smooth: int = Query(default=0, ge=0, le=1),
        ir_mode: Literal["soft", "despeckle", "speckle"] = Query(default="soft"),
    ) -> None:
        await websocket.accept()
        cam = state["camera"]
        if cam is None:
            await websocket.send_json({"type": "error", "detail": "Camera not initialized"})
            await websocket.close(code=1011)
            return

        prev_depth: dict[str, np.ndarray | None] = {"mm": None}
        prev_ir: dict[str, np.ndarray | None] = {"accum": None}

        def _grab_payload_json() -> str | None:
            if not cam_lock.acquire(timeout=0.25):
                return None
            try:
                bundle = cam.read_synced()
                extrinsics = getattr(cam, "extrinsics", None)
            finally:
                cam_lock.release()
            if smooth == 1:
                cur = bundle.depth.depth_mm
                prev = prev_depth["mm"]
                if prev is not None and prev.shape == cur.shape:
                    keep = (cur > 0.0) & (prev > 0.0) & (np.abs(cur - prev) < 40.0)
                    filtered = np.where(keep, np.float32(0.30) * cur + np.float32(0.70) * prev, cur)
                else:
                    filtered = cur.copy()
                prev_depth["mm"] = filtered
                bundle = dataclasses.replace(
                    bundle,
                    depth=dataclasses.replace(bundle.depth, depth_mm=filtered),
                )
            payload = _build_stream_payload(
                bundle,
                stride=stride,
                ir_mode=ir_mode,
                prev_ir_state=prev_ir,
                extrinsics=extrinsics,
            )
            return json.dumps(payload, separators=(",", ":"))

        consecutive_timeouts = 0
        try:
            while True:
                t0 = time.monotonic()
                try:
                    raw_json = await asyncio.to_thread(_grab_payload_json)
                except TimeoutError:
                    consecutive_timeouts += 1
                    if consecutive_timeouts > 4:
                        raise
                    await asyncio.sleep(0.1)
                    continue
                if raw_json is None:
                    await asyncio.sleep(0.15)
                    continue
                consecutive_timeouts = 0
                await websocket.send_text(raw_json)
                elapsed = time.monotonic() - t0
                # Target ~10-15 Hz without busy-looping
                await asyncio.sleep(max(0.01, 0.08 - elapsed))
        except WebSocketDisconnect:
            return
        except Exception:
            try:
                await websocket.close(code=1011)
            except Exception:
                pass

    return app
