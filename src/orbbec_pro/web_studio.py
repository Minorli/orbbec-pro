"""Real-time FastAPI + Three.js WebGL 3D Studio for Orbbec Astra Pro."""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import threading
import time
from contextlib import asynccontextmanager
from typing import Any, Literal

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from orbbec_pro.types import DepthPrecision, IRFrame, SyncedFrameBundle


class ControlRequest(BaseModel):
    """Hardware actuator and audio gain control payload."""

    laser: bool | None = None
    ldp: bool | None = None
    precision: Literal["100um", "1mm"] | None = None
    ir_enabled: bool | None = None
    ir_resolution: Literal["1280x1024", "1280x960", "640x480"] | None = None
    ir_gain: int | None = Field(default=None, ge=0, le=1000)
    ir_exposure: int | None = Field(default=None, ge=0, le=100000)
    mic_gain_db: float | None = Field(default=None, ge=0.0, le=60.0)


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


def _encode_jpeg_b64(img_bgr: np.ndarray, quality: int = 80) -> str:
    """Encode a BGR uint8 image as base64 JPEG string."""
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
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
        ir_bgr = cv2.cvtColor(ir_u8, cv2.COLOR_GRAY2BGR)
        ir_jpg_b64 = _encode_jpeg_b64(ir_bgr, quality=88)

    pc = _pc_mod.depth_to_pointcloud(
        bundle.depth,
        rgb=bundle.rgb,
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
      grid-template-rows: 52px 1fr;
      height: 100vh;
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
      main { grid-template-columns: 1fr; overflow-y: auto; }
      .sub-grid { grid-template-columns: repeat(2, 1fr); }
      aside.sidebar { border-left: none; border-top: 1px solid var(--border); }
      html, body { overflow: auto; }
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
            <option value="1280x1024" selected>1280×1024 SXGA (1.3MP)</option>
            <option value="1280x960">1280×960 (4:3 HD)</option>
            <option value="640x480">640×480 (VGA)</option>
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
          <input id="sl-ir-gain" type="range" min="100" max="600" step="10" value="200" />
          <span id="val-ir-gain" class="val">200</span>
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

<div id="pro-tooltip" role="tooltip" aria-hidden="true"></div>

<div id="glossary-modal" class="glossary-modal" role="dialog" aria-modal="true" aria-hidden="true">
  <div class="glossary-dialog">
    <div class="glossary-header">
      <div class="glossary-title-wrap">
        <span class="glossary-title" data-i18n="glossary_title">📖 术语速查词典 // Hardware Glossary</span>
        <span id="glossary-count" class="glossary-count">27 terms</span>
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
      phys: '通过衍射光学元件 (DOE) 将 850nm 不可见激光投射为高密度散斑图样。MX400 固件带有自动功率控制 (APC) 看门狗 (~250ms)，关断后需抑制重燃以防误亮。',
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
      head: 'IR Resolution — SXGA 1280×1024 / 1280×960 / VGA',
      zhSub: '原生 1.31MP SXGA 红外传感器分辨率切换',
      phys: 'Astra Pro 的 850nm 红外 CMOS 支持原生 1280×1024 SXGA 全幅面输出（相比 640×480 VGA 像素数提升 4.27×）。全屏放大观察激光散斑、人脸细节或暗场物体边缘更锐利。',
      guide: '默认 1280×1024 SXGA (1.3MP)；若 USB 带宽紧张或需要更高帧率，可切至 1280×960 或 640×480。',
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
      head: 'IR Gain — CMOS Analog/PGA Gain (100–600)',
      zhSub: '红外成像传感器信号放大增益',
      phys: '放大光电二极管输出的模拟电压信号。提高增益可在远距或深色物体表面提亮散斑，但会同步放大底噪与热噪点。',
      guide: '室内常规 150–250；远距暗场景可适当提至 300–450；避免过曝导致散斑连成白块。',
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
  };

  const GLOSSARY_ORDER = [
    'fps', 'pts', 'ctr', 'valid', 'skew', 'mode',
    'density', 'denoise', 'colormode', 'ptsize',
    'vp_rgb', 'vp_depth', 'vp_ir', 'vp_doa',
    'laser', 'ldp', 'precision', 'irstream', 'irres', 'irmode',
    'irgain', 'irexp', 'micgain',
    'ircompare', 'liveness', 'body3d', 'telemetry',
  ];

  const ZOOM_META_TITLES = {
    rgb:        { bi: 'RGB UVC 彩图', en: 'RGB UVC Stream', zh: 'RGB 彩色视频流' },
    depth:      { bi: 'Depth Turbo 深度 (0.4-4.0m)', en: 'Depth Turbo (0.4-4.0m)', zh: '深度伪彩图 (0.4-4.0m)' },
    ir:         { bi: '850nm IR 散斑红外', en: '850nm IR / Speckle', zh: '850nm 红外散斑图' },
    doa:        { bi: 'Dual-Mic DOA 声源雷达', en: 'Dual-Mic DOA Radar', zh: '双麦声源定位雷达' },
    'ir-compare': { bi: 'IR Speckle vs NIR 散斑对比', en: 'IR Speckle vs Passive NIR', zh: '主动散斑 vs 被动红外对比' },
    perception: { bi: '3D Perception 感知快照', en: '3D Perception Snapshot', zh: '3D 空间感知快照' },
  };

  const ZOOM_CHANNELS = ['rgb', 'depth', 'ir', 'doa'];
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
      this.resize();
      window.addEventListener('resize', () => this.resize());
      el('renderer-badge').textContent = 'Canvas2D Fallback';
    }
    resize() {
      const r = this.canvas.parentElement.getBoundingClientRect();
      this.canvas.width = Math.max(100, Math.floor(r.width));
      this.canvas.height = Math.max(100, Math.floor(r.height));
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
      const timeout = new Promise((_, rej) => setTimeout(() => rej(new Error('Three.js CDN timeout')), 4500));
      const [THREE, { OrbitControls }] = await Promise.race([
        Promise.all([
          import('https://unpkg.com/three@0.165.0/build/three.module.js'),
          import('https://unpkg.com/three@0.165.0/examples/jsm/controls/OrbitControls.js'),
        ]),
        timeout,
      ]);
      const scene = new THREE.Scene();
      scene.background = new THREE.Color(0x070b11);
      const camera = new THREE.PerspectiveCamera(55, container.clientWidth / Math.max(1, container.clientHeight), 10, 20000);
      camera.position.set(-450, 350, -350);

      const renderer = new THREE.WebGLRenderer({ antialias: true });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.setSize(container.clientWidth, container.clientHeight);
      container.insertBefore(renderer.domElement, container.firstChild);

      const controls = new OrbitControls(camera, renderer.domElement);
      controls.target.set(0, 0, 1200);
      controls.enableDamping = true;
      controls.dampingFactor = 0.08;
      controls.update();

      const grid = new THREE.GridHelper(4000, 20, 0x1e3a5f, 0x111c2e);
      grid.position.set(0, -600, 1500);
      scene.add(grid);
      const axes = new THREE.AxesHelper(350);
      scene.add(axes);

      const geometry = new THREE.BufferGeometry();
      const material = new THREE.PointsMaterial({ size: 8, vertexColors: true, sizeAttenuation: true });
      const pointsObj = new THREE.Points(geometry, material);
      scene.add(pointsObj);

      const onResize = () => {
        const w = Math.max(100, container.clientWidth);
        const h = Math.max(100, container.clientHeight);
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
      };
      window.addEventListener('resize', onResize);

      const animate = () => {
        requestAnimationFrame(animate);
        controls.update();
        renderer.render(scene, camera);
      };
      animate();

      el('renderer-badge').textContent = 'WebGL Three.js';
      return {
        setPointSize(s) { material.size = s * 3.5; },
        resetView() {
          camera.position.set(-450, 350, -350);
          controls.target.set(0, 0, 1200);
          controls.update();
        },
        updatePoints(xyz, rgb) {
          // Flip Y so camera-down becomes world-up in Three.js
          const n = xyz.length / 3;
          const pos = new Float32Array(xyz.length);
          const col = new Float32Array(rgb.length);
          for (let i = 0; i < n; i++) {
            const j = i * 3;
            pos[j] = xyz[j];
            pos[j + 1] = -xyz[j + 1];
            pos[j + 2] = xyz[j + 2];
            col[j] = rgb[j] / 255.0;
            col[j + 1] = rgb[j + 1] / 255.0;
            col[j + 2] = rgb[j + 2] / 255.0;
          }
          geometry.setAttribute('position', new THREE.BufferAttribute(pos, 3));
          geometry.setAttribute('color', new THREE.BufferAttribute(col, 3));
          geometry.attributes.position.needsUpdate = true;
          geometry.attributes.color.needsUpdate = true;
          geometry.computeBoundingSphere();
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
    if (mode === 'ir-compare') {
      const src = el('img-ir-compare').getAttribute('src');
      if (!src) return;
    } else if (mode === 'perception') {
      const src = el('img-perception').getAttribute('src');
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
    } else if (mode === 'ir-compare' || mode === 'perception') {
      zoomDoaWrap.style.display = 'none';
      zoomPh.style.display = 'none';
      const srcImg = el(mode === 'ir-compare' ? 'img-ir-compare' : 'img-perception');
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

  function connectWS() {
    if (reconnectTimer) { clearTimeout(reconnectTimer); reconnectTimer = null; }
    if (activeWs) {
      activeWs.onclose = null;
      try { activeWs.close(); } catch (_) {}
      activeWs = null;
    }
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
    const res = await fetch('/api/control', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (data.telemetry) renderTelemetry(data.telemetry);
    return data;
  }

  function setToggle(idOn, idOff, state) {
    el(idOn).classList.toggle('active', state === true);
    el(idOff).classList.toggle('active', state === false);
  }

  function renderTelemetry(t) {
    el('box-telemetry').textContent = JSON.stringify(t, null, 2);
    setToggle('btn-laser-on', 'btn-laser-off', t.laser_enabled);
    setToggle('btn-ldp-on', 'btn-ldp-off', t.ldp_enabled);
    if (typeof t.ir_gain === 'number') {
      el('sl-ir-gain').value = t.ir_gain;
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
      renderTelemetry(await res.json());
    } catch (e) {
      el('box-telemetry').textContent = `Error: ${e}`;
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
    }
  };

  el('btn-liveness').onclick = async () => {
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
    }
  };

  el('btn-body').onclick = async () => {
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
    state: dict[str, Any] = {
        "camera": camera,
        "owns_camera": camera is None,
        "mic_gain_db": None,
        "precision": "100um",
        "ir_enabled": True,
        "face_engine": None,
        "body_tracker": None,
    }

    def _get_camera() -> Any:
        cam = state["camera"]
        if cam is None:
            raise HTTPException(status_code=503, detail="Camera is not initialized")
        return cam

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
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

    app = FastAPI(
        title="Orbbec Astra Pro 3D Web Studio",
        version="0.1.4",
        lifespan=lifespan,
    )
    app.state.studio_state = state

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(content=_studio_html())

    @app.get("/api/telemetry")
    async def api_telemetry() -> JSONResponse:
        cam = _get_camera()

        def _read() -> dict[str, Any]:
            with cam_lock:
                tel = cam.get_telemetry()
            return _to_jsonable(tel)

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
                tel = _to_jsonable(cam.get_telemetry())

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
                if state["face_engine"] is None:
                    state["face_engine"] = FaceLivenessEngine3D()
                engine = state["face_engine"]
                verdict = engine.evaluate(bundle)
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
                if state["body_tracker"] is None:
                    state["body_tracker"] = BodyGestureTracker3D()
                tracker = state["body_tracker"]
                pose = tracker.process(bundle)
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

        def _grab_payload() -> dict[str, Any]:
            with cam_lock:
                bundle = cam.read_synced()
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
            return _build_stream_payload(
                bundle,
                stride=stride,
                ir_mode=ir_mode,
                prev_ir_state=prev_ir,
            )

        try:
            while True:
                t0 = time.monotonic()
                payload = await asyncio.to_thread(_grab_payload)
                await websocket.send_json(payload)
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
