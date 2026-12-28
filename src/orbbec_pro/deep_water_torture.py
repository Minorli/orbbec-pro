"""Deep-Water Silicon Reverse-Engineering & Bare-Metal Torture Suite for Orbbec Astra Pro.

Pushes empirical knowledge of the Orbbec Astra Pro (MX400/PS1080 ``2bc5:0403`` +
Sonix ``SN9C29x`` UVC ``2bc5:0501`` + USB Audio ``hw:Pro,0``) to the bare-metal
hardware ceiling across 6 deep-water hardware frontiers:

1. Sonix ``SN9C29x`` UVC Extension Unit (UnitID=3) strictly read-only audit &
   dim-light 720p MJPG auto-exposure FPS unlock probe (``backlight_compensation``).
2. True command-to-photon 850nm laser pipeline latency (USB ioctl -> dark photon
   & speckle recovery) and 2-camera Time-Division Multiplexing (TDM) strobe ceiling.
3. Hardware ``HOLE_FILTER (0x10801004)`` & ``SOFTWARE_FILTER (0x2080FF43)``
   edge flying-pixel / bridging artifact torture.
4. ``IR_GAIN (11)`` x ``IR_EXPOSURE (12)`` 2D HDR Depth operating envelope sweep
   and optimal 3-bracket HDR union recovery.
5. Spatial planarity radial depth warp (un-calibrated barrel/pincushion curvature)
   and local 7x7 grazing incidence angle survival curve.
6. Dual-mic ALSA ``hw:Pro,0`` audio crosstalk, 1 kHz USB SOF power-rail whine, and
   xHCI buffer overrun audit under max USB 2.0 load (~37 MB/s Depth+IR+RGB).
"""

from __future__ import annotations

import ctypes
import fcntl
import json
import math
import os
import select
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from orbbec_pro import openni2_bindings as oni
from orbbec_pro.audio_array import discover_astra_audio_device
from orbbec_pro.benchmark_limits import (
    XN_STREAM_PROPERTY_HOLE_FILTER,
    XN_STREAM_PROPERTY_SOFTWARE_FILTER,
    compute_interval_stats,
)
from orbbec_pro.rgb_uvc import OrbbecUVCCamera, discover_orbbec_uvc_device

# ---------------------------------------------------------------------------
# Public constants & low-level Linux UVC Extension Unit ABI
# ---------------------------------------------------------------------------

DEFAULT_DEEP_WATER_REPORT_PATH = (
    Path(__file__).resolve().parents[2]
    / "docs"
    / "assets"
    / "deep_water_limits_report.json"
)

SONIX_XU_UNIT_ID = 3
SONIX_XU_GUID = "{28f03370-6311-4a2e-ba2c-6890eb334016}"
SONIX_XU_SELECTORS = (1, 2, 3, 4, 5, 6, 7, 8)

# Linux /usr/include/linux/usb/video.h request codes
UVC_SET_CUR = 0x01  # EXPLICITLY FORBIDDEN in read-only XU audit
UVC_GET_CUR = 0x81
UVC_GET_MIN = 0x82
UVC_GET_MAX = 0x83
UVC_GET_RES = 0x84
UVC_GET_LEN = 0x85
UVC_GET_INFO = 0x86
UVC_GET_DEF = 0x87

READONLY_UVC_QUERIES: frozenset[int] = frozenset(
    {
        UVC_GET_CUR,
        UVC_GET_MIN,
        UVC_GET_MAX,
        UVC_GET_RES,
        UVC_GET_LEN,
        UVC_GET_INFO,
        UVC_GET_DEF,
    }
)

# Known Sonix SN9C29x XU1 ({28f03370-6311-4a2e-ba2c-6890eb334016}) selector hints
SONIX_XU_SELECTOR_HINTS: dict[int, str] = {
    1: "ASIC register access (SN9C29x internal register R/W)",
    2: "I2C / CMOS sensor register access",
    3: "SPI serial flash access (READ-ONLY AUDITED; NEVER WRITTEN)",
    4: "EEPROM / GPIO / vendor extended control",
    5: "Firmware / extended ISP parameter block",
}

HDR_SWEEP_GAINS: tuple[int, ...] = (48, 96, 192)
HDR_SWEEP_EXPOSURES: tuple[int, ...] = (350, 1049, 2200, 3800)

RADIAL_WARP_RINGS: tuple[tuple[float, float], ...] = (
    (0.0, 0.25),
    (0.25, 0.50),
    (0.50, 0.75),
    (0.75, 1.00),
)

GRAZING_ANGLE_BINS_DEG: tuple[tuple[float, float], ...] = (
    (0.0, 20.0),
    (20.0, 40.0),
    (40.0, 60.0),
    (60.0, 72.0),
    (72.0, 82.0),
    (82.0, 90.0),
)

USB_SOF_HARMONICS_HZ: tuple[float, ...] = (1000.0, 2000.0, 3000.0, 4000.0)


class UvcXuControlQuery(ctypes.Structure):
    """Exact Linux ``struct uvc_xu_control_query`` ABI layout (16 bytes on x86_64).

    C definition (``/usr/include/linux/uvcvideo.h``):
        struct uvc_xu_control_query {
            __u8 unit;      // offset 0
            __u8 selector;  // offset 1
            __u8 query;     // offset 2 (+1 pad byte before __u16)
            __u16 size;     // offset 4 (+2 pad bytes before pointer on 64-bit)
            __u8 *data;     // offset 8 (8 bytes on 64-bit)
        };
    """

    _fields_ = [
        ("unit", ctypes.c_uint8),
        ("selector", ctypes.c_uint8),
        ("query", ctypes.c_uint8),
        ("size", ctypes.c_uint16),
        ("data", ctypes.c_void_p),
    ]


# _IOWR('u', 0x21, struct uvc_xu_control_query) -> 0xC0107521 on 64-bit Linux
UVCIOC_CTRL_QUERY: int = (
    (3 << 30)
    | (ctypes.sizeof(UvcXuControlQuery) << 16)
    | (ord("u") << 8)
    | 0x21
)


# ---------------------------------------------------------------------------
# Strict RFC-8259 JSON sanitization
# ---------------------------------------------------------------------------


def sanitize_json_payload(obj: Any) -> Any:
    """Recursively convert numpy types and replace NaN/Inf floats with None."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return sanitize_json_payload(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): sanitize_json_payload(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_payload(v) for v in obj]
    return str(obj)


# ---------------------------------------------------------------------------
# Pure offline-testable analytical helpers
# ---------------------------------------------------------------------------


def decode_uvc_get_info(info_byte: int) -> dict[str, Any]:
    """Decode UVC 1.1/1.5 ``GET_INFO`` capability bitmask byte."""
    b = int(info_byte) & 0xFF
    return {
        "raw_byte": b,
        "raw_hex": f"0x{b:02x}",
        "supports_get": bool(b & 0x01),
        "supports_set": bool(b & 0x02),
        "disabled_by_auto": bool(b & 0x04),
        "autoupdate": bool(b & 0x08),
        "asynchronous": bool(b & 0x10),
        "reserved_high_bits": (b >> 5) & 0x07,
    }


def uvc_xu_readonly_query(
    fd: int,
    unit: int,
    selector: int,
    query: int,
    size: int,
) -> bytes:
    """Issue a strictly READ-ONLY ``UVCIOC_CTRL_QUERY`` ioctl to a UVC XU.

    Refuses any non-read-only query code (including ``UVC_SET_CUR = 0x01``)
    before ever invoking ``fcntl.ioctl``, guaranteeing SPI flash and ASIC
    registers remain 100% untouched.
    """
    if query not in READONLY_UVC_QUERIES:
        raise ValueError(
            f"Refusing non-read-only UVC XU query 0x{int(query):02x}; "
            "only UVC_GET_* queries are permitted."
        )
    if size <= 0 or size > 256:
        raise ValueError(f"Invalid UVC XU read buffer size: {size}")

    buf = (ctypes.c_uint8 * size)()
    req = UvcXuControlQuery(
        unit=int(unit) & 0xFF,
        selector=int(selector) & 0xFF,
        query=int(query) & 0xFF,
        size=int(size) & 0xFFFF,
        data=ctypes.addressof(buf),
    )
    fcntl.ioctl(fd, UVCIOC_CTRL_QUERY, req, True)
    return bytes(buf)


def compute_ir_speckle_laplacian_energy(ir_u16: NDArray[np.uint16]) -> float:
    """Compute mean absolute 4-neighbor Laplacian energy of an 850nm IR frame.

    Active structured-light speckle produces high-frequency spatial texture
    (large Laplacian energy); passive ambient IR with laser OFF collapses to
    smooth low-frequency illumination (near-zero Laplacian energy).
    """
    arr = np.asarray(ir_u16, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] < 3:
        raise ValueError(f"Expected 2D IR frame >= 3x3, got shape {arr.shape}")
    lap = (
        arr[:-2, 1:-1]
        + arr[2:, 1:-1]
        + arr[1:-1, :-2]
        + arr[1:-1, 2:]
        - 4.0 * arr[1:-1, 1:-1]
    )
    return float(np.mean(np.abs(lap)))


def compute_tdm_strobe_ceiling(
    dark_latencies_ms: list[float],
    recovery_latencies_ms: list[float],
    frame_period_ms: float = 1000.0 / 30.0,
    guard_ms: float = 5.0,
) -> dict[str, Any]:
    """Derive 2-camera laser Time-Division Multiplexing (TDM) cycle period & Hz.

    Models two overlapping Astra Pros alternating 850nm laser projection to
    eliminate mutual structured-light speckle interference:
    - Strict zero-overlap TDM: turn A OFF -> wait ``t_dark`` (+ guard) -> turn B ON
      -> wait ``t_recover`` (which delivers B's first clean active frame) -> repeat.
      Worst-case conservative half-cycle adds 1 extra settle/capture frame.
    - Pipelined (max-latency) TDM: command A OFF and B ON staggered by
      ``max(t_dark, t_recover) + guard``.
    """
    dark = [float(x) for x in dark_latencies_ms if math.isfinite(x) and x > 0.0]
    rec = [float(x) for x in recovery_latencies_ms if math.isfinite(x) and x > 0.0]
    if not dark or not rec:
        return {
            "valid": False,
            "reason": "Missing dark or recovery latency measurements",
        }

    dark_mean = float(np.mean(dark))
    dark_max = float(np.max(dark))
    rec_mean = float(np.mean(rec))
    rec_max = float(np.max(rec))

    # Strict zero-overlap TDM (guaranteed 0% dual-laser overlap)
    # Using mean latencies: 1 clean active frame captured upon recovery arrival
    strict_mean_half_ms = dark_mean + rec_mean + guard_ms
    strict_mean_cycle_ms = 2.0 * strict_mean_half_ms
    strict_mean_hz = 1000.0 / strict_mean_cycle_ms

    # Conservative worst-case (max observed latencies + 1 full capture frame dwell)
    conservative_half_ms = dark_max + rec_max + frame_period_ms + guard_ms
    conservative_cycle_ms = 2.0 * conservative_half_ms
    conservative_hz = 1000.0 / conservative_cycle_ms

    # Pipelined overlap-tolerant TDM (staggered switch)
    pipelined_half_ms = max(dark_max, rec_max) + frame_period_ms + guard_ms
    pipelined_cycle_ms = 2.0 * pipelined_half_ms
    pipelined_hz = 1000.0 / pipelined_cycle_ms

    return {
        "valid": True,
        "frame_period_ms": round(float(frame_period_ms), 3),
        "safety_guard_ms": round(float(guard_ms), 2),
        "mean_command_to_dark_ms": round(dark_mean, 3),
        "max_command_to_dark_ms": round(dark_max, 3),
        "mean_command_to_recovery_ms": round(rec_mean, 3),
        "max_command_to_recovery_ms": round(rec_max, 3),
        "strict_zero_overlap_mean_cycle_ms": round(strict_mean_cycle_ms, 2),
        "strict_zero_overlap_per_camera_hz": round(strict_mean_hz, 3),
        "conservative_worst_case_cycle_ms": round(conservative_cycle_ms, 2),
        "conservative_per_camera_hz": round(conservative_hz, 3),
        "pipelined_staggered_cycle_ms": round(pipelined_cycle_ms, 2),
        "pipelined_per_camera_hz": round(pipelined_hz, 3),
    }


def analyze_edge_flying_pixels(
    depth_mm_stack: NDArray[np.floating[Any]],
    step_grad_mm: float = 80.0,
    neighbor_tol_mm: float = 25.0,
    min_consistent_neighbors: int = 2,
) -> dict[str, Any]:
    """Quantify valid coverage and isolated/bridging edge flying pixels on depth discontinuities.

    A valid pixel is classified as an **edge flying pixel** if:
      1. Its local 3x3 valid-neighbor depth gradient exceeds ``step_grad_mm``
         (default ``> 80 mm``, placing it on a depth step discontinuity), AND
      2. Fewer than ``min_consistent_neighbors`` (default ``< 2``) of its valid
         8-neighbors lie within ``±neighbor_tol_mm`` (default ``±25 mm``).
    """
    stack = np.asarray(depth_mm_stack, dtype=np.float32)
    if stack.ndim == 2:
        stack = stack[np.newaxis, :, :]
    if stack.ndim != 3 or stack.shape[1] < 3 or stack.shape[2] < 3:
        raise ValueError(f"Expected (N, H>=3, W>=3) depth stack, got {stack.shape}")

    n_frames, h, w = stack.shape
    offsets = (
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    )

    valid_ratios: list[float] = []
    step_edge_counts: list[int] = []
    flying_counts: list[int] = []
    flying_rates_of_edges: list[float] = []
    isolated_any_counts: list[int] = []

    for i in range(n_frames):
        d = stack[i]
        v = d > 0.0
        valid_ratios.append(float(np.count_nonzero(v)) / float(h * w))

        center = d[1:-1, 1:-1]
        v_center = v[1:-1, 1:-1]
        max_grad = np.zeros_like(center, dtype=np.float32)
        consistent = np.zeros(center.shape, dtype=np.uint8)
        valid_nbrs = np.zeros(center.shape, dtype=np.uint8)

        for dy, dx in offsets:
            ys = slice(1 + dy, h - 1 + dy)
            xs = slice(1 + dx, w - 1 + dx)
            nbr = d[ys, xs]
            v_nbr = v[ys, xs]
            both = v_center & v_nbr
            diff = np.where(both, np.abs(nbr - center), np.float32(0.0))
            max_grad = np.maximum(max_grad, diff)
            consistent += (both & (diff <= neighbor_tol_mm)).astype(np.uint8)
            valid_nbrs += both.astype(np.uint8)

        step_edge_mask = v_center & (max_grad > step_grad_mm)
        flying_mask = step_edge_mask & (consistent < min_consistent_neighbors)
        isolated_mask = v_center & (consistent < min_consistent_neighbors)

        n_edge = int(np.count_nonzero(step_edge_mask))
        n_fly = int(np.count_nonzero(flying_mask))
        n_iso = int(np.count_nonzero(isolated_mask))

        step_edge_counts.append(n_edge)
        flying_counts.append(n_fly)
        isolated_any_counts.append(n_iso)
        flying_rates_of_edges.append(float(n_fly) / float(n_edge) if n_edge > 0 else 0.0)

    # Temporal flicker on edge-adjacent pixels across stack
    ever_valid = np.any(stack > 0.0, axis=0)
    always_valid = np.all(stack > 0.0, axis=0)
    flicker_pixels = int(np.count_nonzero(ever_valid & ~always_valid))

    return {
        "frames_analyzed": int(n_frames),
        "step_grad_threshold_mm": float(step_grad_mm),
        "neighbor_tol_mm": float(neighbor_tol_mm),
        "min_consistent_neighbors": int(min_consistent_neighbors),
        "valid_ratio_mean": round(float(np.mean(valid_ratios)), 5),
        "valid_ratio_std": round(float(np.std(valid_ratios)), 5),
        "step_edge_pixel_count_mean": round(float(np.mean(step_edge_counts)), 2),
        "edge_flying_pixel_count_mean": round(float(np.mean(flying_counts)), 2),
        "edge_flying_pixel_count_min": int(np.min(flying_counts)),
        "edge_flying_pixel_count_max": int(np.max(flying_counts)),
        "edge_flying_fraction_of_step_edges": round(float(np.mean(flying_rates_of_edges)), 5),
        "total_isolated_pixel_count_mean": round(float(np.mean(isolated_any_counts)), 2),
        "temporal_boundary_flicker_pixels": flicker_pixels,
    }


def select_hdr_depth_brackets(
    grid_points: list[dict[str, Any]],
    valid_masks: dict[tuple[int, int], NDArray[np.bool_]],
) -> dict[str, Any]:
    """Select optimal 3-Bracket HDR Depth profiles and compute union coverage gain.

    Brackets:
      1. ``bracket_low_antiglare``: minimizes IR saturation while preserving near-zone depth.
      2. ``bracket_nominal``: factory nominal ``(96, 1049)`` if present, else highest overall coverage.
      3. ``bracket_high_dark_boost``: maximizes union valid coverage gain (especially far/dark zones).
    """
    if not grid_points:
        return {"valid": False, "reason": "Empty HDR grid"}

    def _key(pt: dict[str, Any]) -> tuple[int, int]:
        return (int(pt["ir_gain"]), int(pt["ir_exposure"]))

    def _product(pt: dict[str, Any]) -> int:
        return int(pt["ir_gain"]) * int(pt["ir_exposure"])

    # 1. Nominal bracket: prefer exact (96, 1049) if available
    nominal = next(
        (p for p in grid_points if _key(p) == (96, 1049)),
        max(grid_points, key=lambda p: float(p.get("depth_valid_ratio") or 0.0)),
    )
    nom_key = _key(nominal)
    nom_mask = valid_masks[nom_key]
    total_px = float(nom_mask.size)
    nom_valid_ratio = float(np.count_nonzero(nom_mask)) / total_px

    # 2. Low anti-glare bracket: among lower-energy settings (< nominal gain*exp),
    # minimize saturation while keeping usable valid ratio & near-zone fill
    low_candidates = [p for p in grid_points if _product(p) < _product(nominal)]
    if not low_candidates:
        low_candidates = list(grid_points)

    def _low_score(p: dict[str, Any]) -> tuple[float, float, float]:
        sat = float(p.get("ir_saturated_pixel_pct") or 0.0)
        near = p.get("near_zone_valid_ratio")
        near_v = float(near) if near is not None else float(p.get("depth_valid_ratio") or 0.0)
        v_all = float(p.get("depth_valid_ratio") or 0.0)
        # Prefer high near retention + low saturation, while not collapsing overall scene
        usable_bonus = 1.0 if v_all >= 0.35 else 0.0
        return (usable_bonus, near_v - 0.05 * sat, -sat)

    low_bracket = max(low_candidates, key=_low_score)

    # 3. High dark/far boost bracket: among higher-energy settings (> nominal gain*exp),
    # maximize incremental union pixels added on top of (nominal | low)
    high_candidates = [p for p in grid_points if _product(p) > _product(nominal)]
    if not high_candidates:
        high_candidates = [p for p in grid_points if _key(p) != nom_key] or list(grid_points)

    base_union = nom_mask | valid_masks[_key(low_bracket)]

    def _high_score(p: dict[str, Any]) -> tuple[int, float]:
        m = valid_masks[_key(p)]
        union_px = int(np.count_nonzero(base_union | m))
        far = p.get("far_zone_valid_ratio")
        far_v = float(far) if far is not None else float(p.get("depth_valid_ratio") or 0.0)
        return (union_px, far_v)

    high_bracket = max(high_candidates, key=_high_score)

    union_3 = nom_mask | valid_masks[_key(low_bracket)] | valid_masks[_key(high_bracket)]
    union_all = np.zeros_like(nom_mask, dtype=np.bool_)
    for m in valid_masks.values():
        union_all |= m

    union_3_ratio = float(np.count_nonzero(union_3)) / total_px
    union_all_ratio = float(np.count_nonzero(union_all)) / total_px
    abs_gain_pct = (union_3_ratio - nom_valid_ratio) * 100.0
    nom_holes = max(1.0 - nom_valid_ratio, 1e-9)
    hole_reduction_pct = ((union_3_ratio - nom_valid_ratio) / nom_holes) * 100.0

    def _compact(p: dict[str, Any]) -> dict[str, Any]:
        return {
            "ir_gain": int(p["ir_gain"]),
            "ir_exposure": int(p["ir_exposure"]),
            "gain_x_exposure": _product(p),
            "depth_valid_ratio": p.get("depth_valid_ratio"),
            "near_zone_valid_ratio": p.get("near_zone_valid_ratio"),
            "far_zone_valid_ratio": p.get("far_zone_valid_ratio"),
            "ir_saturated_pixel_pct": p.get("ir_saturated_pixel_pct"),
            "pixel_temporal_sigma_mm": p.get("pixel_temporal_sigma_mm"),
        }

    return {
        "valid": True,
        "bracket_low_antiglare": _compact(low_bracket),
        "bracket_nominal": _compact(nominal),
        "bracket_high_dark_boost": _compact(high_bracket),
        "nominal_valid_ratio": round(nom_valid_ratio, 5),
        "union_3bracket_valid_ratio": round(union_3_ratio, 5),
        "union_all_grid_valid_ratio": round(union_all_ratio, 5),
        "absolute_coverage_gain_pct_pts": round(abs_gain_pct, 3),
        "relative_hole_reduction_pct": round(hole_reduction_pct, 2),
        "new_pixels_recovered_by_3bracket": int(
            np.count_nonzero(union_3 & ~nom_mask)
        ),
    }


def analyze_planar_radial_warp(
    depth_mm: NDArray[np.floating[Any]],
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    inlier_thresh_mm: float = 20.0,
    ransac_iters: int = 400,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit the largest continuous 3D plane via RANSAC + SVD and measure radial depth warp.

    Normalized image radius is ``r = hypot(u - cx, v - cy) / hypot(max(cx, W-cx), max(cy, H-cy))``,
    mapping the optical center to ``r = 0.0`` and the image corners to ``r = 1.0``.
    Signed residual is oriented so positive means surface bows toward the camera
    (closer than best-fit plane) and negative means away from the camera.
    """
    d = np.asarray(depth_mm, dtype=np.float64)
    if d.ndim != 2 or d.shape[0] < 16 or d.shape[1] < 16:
        raise ValueError(f"Expected 2D depth map >= 16x16, got {d.shape}")
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError("Focal lengths fx, fy must be positive")

    h, w = d.shape
    valid = np.isfinite(d) & (d > 250.0) & (d < 10000.0)
    ys, xs = np.nonzero(valid)
    if ys.size < 200:
        return {"valid": False, "reason": f"Too few valid depth pixels ({ys.size})"}

    z = d[ys, xs]
    x3 = (xs.astype(np.float64) - cx) * z / fx
    y3 = (ys.astype(np.float64) - cy) * z / fy
    pts = np.column_stack((x3, y3, z))

    # Subsample for fast deterministic RANSAC
    rng = np.random.default_rng(seed)
    n_pts = pts.shape[0]
    sub_n = min(n_pts, 8000)
    sub_idx = rng.choice(n_pts, size=sub_n, replace=False) if n_pts > sub_n else np.arange(n_pts)
    sub_pts = pts[sub_idx]

    best_normal: NDArray[np.float64] | None = None
    best_d_offset = 0.0
    best_count = -1

    for _ in range(ransac_iters):
        tri = rng.choice(sub_n, size=3, replace=False)
        p0, p1, p2 = sub_pts[tri[0]], sub_pts[tri[1]], sub_pts[tri[2]]
        n_vec = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(n_vec))
        if norm < 1e-3:
            continue
        n_vec /= norm
        d_off = -float(np.dot(n_vec, p0))
        dist = np.abs(sub_pts @ n_vec + d_off)
        cnt = int(np.count_nonzero(dist <= inlier_thresh_mm))
        if cnt > best_count:
            best_count = cnt
            best_normal = n_vec
            best_d_offset = d_off

    if best_normal is None or best_count < 50:
        return {"valid": False, "reason": "RANSAC failed to find a dominant planar surface"}

    # Full-resolution inlier mask -> isolate largest continuous 8-connected component
    full_dist = np.abs(pts @ best_normal + best_d_offset)
    inlier_flat = full_dist <= inlier_thresh_mm
    inlier_mask = np.zeros((h, w), dtype=np.uint8)
    inlier_mask[ys[inlier_flat], xs[inlier_flat]] = 1

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inlier_mask, connectivity=8)
    if num_labels <= 1:
        return {"valid": False, "reason": "No connected planar component found"}

    # Label 0 is background; pick largest foreground component
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_label = int(np.argmax(areas)) + 1
    comp_mask = labels == largest_label
    cy_idx, cx_idx = np.nonzero(comp_mask)
    if cy_idx.size < 100:
        return {"valid": False, "reason": "Largest connected planar component too small"}

    comp_z = d[cy_idx, cx_idx]
    comp_x = (cx_idx.astype(np.float64) - cx) * comp_z / fx
    comp_y = (cy_idx.astype(np.float64) - cy) * comp_z / fy
    comp_pts = np.column_stack((comp_x, comp_y, comp_z))

    # Exact least-squares 3D plane fit via SVD
    centroid = np.mean(comp_pts, axis=0)
    centered = comp_pts - centroid
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    normal = vt[-1]
    normal /= max(float(np.linalg.norm(normal)), 1e-12)
    # Orient normal toward camera origin (negative Z component)
    if normal[2] > 0.0:
        normal = -normal

    # Signed orthogonal distance (positive => point shifted toward camera)
    signed_res = centered @ normal
    global_rms = float(np.sqrt(np.mean(signed_res * signed_res)))
    global_p95 = float(np.percentile(np.abs(signed_res), 95))

    # Plane tilt angle relative to camera optical axis (0 deg = fronto-parallel wall)
    tilt_deg = float(np.degrees(np.arccos(np.clip(abs(normal[2]), 0.0, 1.0))))

    # Normalized image radius r in [0, 1]
    r_max = math.hypot(max(cx, w - cx), max(cy, h - cy))
    r_norm = np.hypot(cx_idx.astype(np.float64) - cx, cy_idx.astype(np.float64) - cy) / max(
        r_max, 1e-9
    )

    ring_profiles: list[dict[str, Any]] = []
    for idx_ring, (r_lo, r_hi) in enumerate(RADIAL_WARP_RINGS):
        if idx_ring == len(RADIAL_WARP_RINGS) - 1:
            rmask = (r_norm >= r_lo) & (r_norm <= r_hi + 1e-9)
        else:
            rmask = (r_norm >= r_lo) & (r_norm < r_hi)
        cnt = int(np.count_nonzero(rmask))
        label = f"[{r_lo:.2f}, {r_hi:.2f}{']' if idx_ring == len(RADIAL_WARP_RINGS) - 1 else ')'}"
        if cnt < 10:
            ring_profiles.append(
                {
                    "ring_r_norm": [r_lo, r_hi],
                    "label": label,
                    "populated": False,
                    "pixel_count": cnt,
                    "mean_radius": None,
                    "signed_mean_residual_mm": None,
                    "rms_residual_mm": None,
                    "std_residual_mm": None,
                }
            )
            continue
        rv = signed_res[rmask]
        ring_profiles.append(
            {
                "ring_r_norm": [r_lo, r_hi],
                "label": label,
                "populated": True,
                "pixel_count": cnt,
                "mean_radius": round(float(np.mean(r_norm[rmask])), 4),
                "signed_mean_residual_mm": round(float(np.mean(rv)), 3),
                "rms_residual_mm": round(float(np.sqrt(np.mean(rv * rv))), 3),
                "std_residual_mm": round(float(np.std(rv)), 3),
            }
        )

    populated_rings = [rp for rp in ring_profiles if rp["populated"]]
    if len(populated_rings) >= 2:
        center_to_edge_warp_mm = float(populated_rings[-1]["signed_mean_residual_mm"]) - float(
            populated_rings[0]["signed_mean_residual_mm"]
        )
    else:
        center_to_edge_warp_mm = 0.0

    # Fit radial quadratic curvature model s(r) = a + b * r^2
    r2 = r_norm * r_norm
    a_quad = np.column_stack((np.ones_like(r2), r2))
    quad_coeffs, _, _, _ = np.linalg.lstsq(a_quad, signed_res, rcond=None)
    quad_warp_mm = float(quad_coeffs[1])

    x_min, y_min = int(np.min(cx_idx)), int(np.min(cy_idx))
    x_max, y_max = int(np.max(cx_idx)), int(np.max(cy_idx))

    return {
        "valid": True,
        "inlier_thresh_mm": float(inlier_thresh_mm),
        "ransac_iters": int(ransac_iters),
        "plane_pixel_count": int(cy_idx.size),
        "plane_coverage_of_frame_pct": round(100.0 * float(cy_idx.size) / float(h * w), 2),
        "plane_bbox_xyxy": [x_min, y_min, x_max, y_max],
        "plane_centroid_mm": [round(float(v), 2) for v in centroid],
        "plane_mean_depth_mm": round(float(np.mean(comp_z)), 2),
        "plane_normal_toward_cam": [round(float(v), 5) for v in normal],
        "plane_tilt_from_frontoparallel_deg": round(tilt_deg, 2),
        "global_plane_rms_mm": round(global_rms, 3),
        "global_plane_p95_abs_mm": round(global_p95, 3),
        "center_to_edge_warp_mm": round(center_to_edge_warp_mm, 3),
        "quadratic_radial_warp_center_to_corner_mm": round(quad_warp_mm, 3),
        "radial_rings": ring_profiles,
    }


def analyze_grazing_incidence_curve(
    depth_mm: NDArray[np.floating[Any]],
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    patch_size: int = 7,
    stride: int = 4,
) -> dict[str, Any]:
    """Measure local 7x7 surface patch survival & roughness vs ray-to-normal incidence angle."""
    d = np.asarray(depth_mm, dtype=np.float64)
    if d.ndim != 2 or d.shape[0] < patch_size or d.shape[1] < patch_size:
        raise ValueError(f"Depth shape {d.shape} smaller than patch_size {patch_size}")

    h, w = d.shape
    valid = np.isfinite(d) & (d > 250.0) & (d < 10000.0)
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    x_map = (uu - cx) * d / fx
    y_map = (vv - cy) * d / fy

    total_patch_px = float(patch_size * patch_size)
    min_valid_for_fit = max(12, int(round(0.25 * total_patch_px)))

    angles_deg: list[float] = []
    survivals: list[float] = []
    roughnesses_mm: list[float] = []
    rejected_step_patches = 0
    total_evaluated = 0

    for y0 in range(0, h - patch_size + 1, stride):
        for x0 in range(0, w - patch_size + 1, stride):
            v_patch = valid[y0 : y0 + patch_size, x0 : x0 + patch_size]
            n_val = int(np.count_nonzero(v_patch))
            if n_val < min_valid_for_fit:
                continue
            total_evaluated += 1

            px = x_map[y0 : y0 + patch_size, x0 : x0 + patch_size][v_patch]
            py = y_map[y0 : y0 + patch_size, x0 : x0 + patch_size][v_patch]
            pz = d[y0 : y0 + patch_size, x0 : x0 + patch_size][v_patch]

            pts = np.column_stack((px, py, pz))
            centroid = np.mean(pts, axis=0)
            centered = pts - centroid
            _, svals, vt = np.linalg.svd(centered, full_matrices=False)
            normal = vt[-1]
            norm_len = float(np.linalg.norm(normal))
            if norm_len < 1e-12:
                continue
            normal /= norm_len

            res = centered @ normal
            rms = float(np.sqrt(np.mean(res * res)))

            # Reject depth step discontinuities masquerading as ultra-grazing slopes:
            # A bimodal step jump across 7x7 has huge residual relative to patch width
            # OR huge Z gap between consecutive sorted Z values (> 80 mm jump inside 7px).
            z_sorted = np.sort(pz)
            max_z_gap = float(np.max(np.diff(z_sorted))) if z_sorted.size > 1 else 0.0
            if max_z_gap > 80.0 or rms > 35.0:
                rejected_step_patches += 1
                continue

            # Ray from camera origin to patch centroid
            ray_norm = float(np.linalg.norm(centroid))
            if ray_norm < 1e-9:
                continue
            ray_dir = centroid / ray_norm
            cos_theta = float(np.clip(abs(np.dot(normal, ray_dir)), 0.0, 1.0))
            theta_deg = float(np.degrees(np.arccos(cos_theta)))

            angles_deg.append(theta_deg)
            survivals.append(float(n_val) / total_patch_px)
            roughnesses_mm.append(rms)

    ang_arr = np.asarray(angles_deg, dtype=np.float64)
    surv_arr = np.asarray(survivals, dtype=np.float64)
    rough_arr = np.asarray(roughnesses_mm, dtype=np.float64)

    bins_out: list[dict[str, Any]] = []
    max_usable_angle_deg: float | None = None
    max_usable_bin_label: str | None = None

    for idx_b, (lo, hi) in enumerate(GRAZING_ANGLE_BINS_DEG):
        if idx_b == len(GRAZING_ANGLE_BINS_DEG) - 1:
            bmask = (ang_arr >= lo) & (ang_arr <= hi + 1e-9)
        else:
            bmask = (ang_arr >= lo) & (ang_arr < hi)
        cnt = int(np.count_nonzero(bmask))
        label = f"[{int(lo)}°, {int(hi)}°{']' if idx_b == len(GRAZING_ANGLE_BINS_DEG) - 1 else ')'}"
        if cnt == 0:
            bins_out.append(
                {
                    "angle_bin_deg": [lo, hi],
                    "label": label,
                    "populated": False,
                    "patch_count": 0,
                    "mean_patch_survival_fraction": None,
                    "full_patch_survival_fraction": None,
                    "median_roughness_mm": None,
                    "mean_roughness_mm": None,
                    "p90_roughness_mm": None,
                    "usable": False,
                }
            )
            continue

        mean_surv = float(np.mean(surv_arr[bmask]))
        full_surv = float(np.mean(surv_arr[bmask] >= 0.90))
        med_r = float(np.median(rough_arr[bmask]))
        mean_r = float(np.mean(rough_arr[bmask]))
        p90_r = float(np.percentile(rough_arr[bmask], 90))
        usable = bool(cnt >= 5 and mean_surv >= 0.70 and med_r <= 10.0)
        if usable:
            max_usable_angle_deg = float(hi)
            max_usable_bin_label = label

        bins_out.append(
            {
                "angle_bin_deg": [lo, hi],
                "label": label,
                "populated": True,
                "patch_count": cnt,
                "mean_patch_survival_fraction": round(mean_surv, 4),
                "full_patch_survival_fraction": round(full_surv, 4),
                "median_roughness_mm": round(med_r, 3),
                "mean_roughness_mm": round(mean_r, 3),
                "p90_roughness_mm": round(p90_r, 3),
                "usable": usable,
            }
        )

    return {
        "patch_size_px": int(patch_size),
        "stride_px": int(stride),
        "total_valid_patches_evaluated": int(total_evaluated),
        "continuous_surface_patches": int(ang_arr.size),
        "rejected_step_edge_patches": int(rejected_step_patches),
        "max_usable_grazing_angle_deg": max_usable_angle_deg,
        "max_usable_bin_label": max_usable_bin_label,
        "usability_criteria": "patch_count>=5, mean_patch_survival>=0.70, median_roughness<=10.0mm",
        "bins": bins_out,
    }


def analyze_audio_crosstalk_and_dropouts(
    samples_i16: NDArray[np.int16],
    sample_rate: int = 16000,
    wall_duration_s: float = 1.0,
    expected_duration_s: float = 1.0,
    stderr_text: str = "",
    zero_run_min_len: int = 8,
) -> dict[str, Any]:
    """Audit stereo PCM capture for xHCI/ALSA dropouts, DC offset, and 1 kHz USB SOF whine."""
    arr = np.asarray(samples_i16, dtype=np.int16)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 64:
        raise ValueError(f"Expected stereo int16 PCM (N>=64, 2), got {arr.shape}")

    n = int(arr.shape[0])
    fs = float(sample_rate)

    # Zero-run dropout detector (contiguous stereo (0, 0) frames >= zero_run_min_len)
    both_zero = (arr[:, 0] == 0) & (arr[:, 1] == 0)
    padded = np.concatenate(([False], both_zero, [False]))
    edges = np.diff(padded.astype(np.int8))
    run_starts = np.flatnonzero(edges == 1)
    run_ends = np.flatnonzero(edges == -1)
    run_lengths = run_ends - run_starts
    zero_run_dropouts = int(np.count_nonzero(run_lengths >= zero_run_min_len))
    max_zero_run = int(np.max(run_lengths)) if run_lengths.size > 0 else 0

    # Normalized float64 signals
    sig = arr.astype(np.float64) / 32768.0
    left = sig[:, 0]
    right = sig[:, 1]

    dc_l_i16 = float(np.mean(arr[:, 0]))
    dc_r_i16 = float(np.mean(arr[:, 1]))
    left_ac = left - float(np.mean(left))
    right_ac = right - float(np.mean(right))

    rms_l = float(np.sqrt(np.mean(left_ac * left_ac)))
    rms_r = float(np.sqrt(np.mean(right_ac * right_ac)))
    rms_stereo = float(np.sqrt(0.5 * (rms_l * rms_l + rms_r * rms_r)))

    def _to_dbfs(amp: float) -> float:
        return float(20.0 * math.log10(max(amp, 1e-7)))

    # Hann-windowed FFT normalized so a full-scale sine wave peaks at 0 dBFS
    mono_ac = 0.5 * (left_ac + right_ac)
    win = np.hanning(n)
    coherent_gain = float(np.sum(win)) / 2.0
    spec = np.abs(np.fft.rfft(mono_ac * win)) / max(coherent_gain, 1e-12)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)

    sof_harmonics: dict[str, dict[str, Any]] = {}
    for f0 in USB_SOF_HARMONICS_HZ:
        if f0 >= fs * 0.49:
            continue
        tone_mask = (freqs >= f0 - 5.0) & (freqs <= f0 + 5.0)
        floor_mask = ((freqs >= f0 - 80.0) & (freqs <= f0 - 20.0)) | (
            (freqs >= f0 + 20.0) & (freqs <= f0 + 80.0)
        )
        tone_amp = float(np.max(spec[tone_mask])) if np.any(tone_mask) else 1e-7
        floor_amp = float(np.median(spec[floor_mask])) if np.any(floor_mask) else 1e-7
        tone_db = _to_dbfs(tone_amp)
        floor_db = _to_dbfs(floor_amp)
        snr_db = tone_db - floor_db
        sof_harmonics[f"{int(f0)}Hz"] = {
            "peak_dbfs": round(tone_db, 2),
            "local_floor_dbfs": round(floor_db, 2),
            "tone_snr_db": round(snr_db, 2),
        }

    overrun_warnings = stderr_text.lower().count("overrun")
    timing_jitter_ms = (float(wall_duration_s) - float(expected_duration_s)) * 1000.0
    eff_rate_hz = float(n) / max(float(wall_duration_s), 1e-6)

    return {
        "sample_count_per_ch": n,
        "sample_rate_hz": int(sample_rate),
        "wall_duration_s": round(float(wall_duration_s), 4),
        "timing_jitter_ms": round(timing_jitter_ms, 2),
        "effective_sample_rate_hz": round(eff_rate_hz, 2),
        "alsa_overrun_warnings": int(overrun_warnings),
        "stderr_snippet": stderr_text.strip()[:300],
        "rms_left_dbfs": round(_to_dbfs(rms_l), 2),
        "rms_right_dbfs": round(_to_dbfs(rms_r), 2),
        "rms_stereo_dbfs": round(_to_dbfs(rms_stereo), 2),
        "dc_offset_left_i16": round(dc_l_i16, 2),
        "dc_offset_right_i16": round(dc_r_i16, 2),
        "dc_offset_left_norm": round(dc_l_i16 / 32768.0, 6),
        "dc_offset_right_norm": round(dc_r_i16 / 32768.0, 6),
        "zero_run_min_len": int(zero_run_min_len),
        "zero_run_dropouts": zero_run_dropouts,
        "max_zero_run_samples": max_zero_run,
        "usb_sof_harmonics": sof_harmonics,
    }


# ---------------------------------------------------------------------------
# Internal OpenNI2 stream property helpers
# ---------------------------------------------------------------------------


def _stream_get_u64(stream: oni.OpenNI2Stream, prop_id: int) -> tuple[bool, int, int | None]:
    rt = stream._rt
    handle = stream._require_handle()
    val = ctypes.c_uint64(0)
    size = ctypes.c_int(ctypes.sizeof(val))
    status = rt.lib.oniStreamGetProperty(
        handle, int(prop_id), ctypes.byref(val), ctypes.byref(size)
    )
    if status == oni.ONI_STATUS_OK:
        return (True, int(status), int(val.value))
    # Fallback try int32
    val32 = ctypes.c_int32(0)
    size32 = ctypes.c_int(ctypes.sizeof(val32))
    status32 = rt.lib.oniStreamGetProperty(
        handle, int(prop_id), ctypes.byref(val32), ctypes.byref(size32)
    )
    if status32 == oni.ONI_STATUS_OK:
        return (True, int(status32), int(val32.value))
    return (False, int(status), None)


def _stream_set_u64(stream: oni.OpenNI2Stream, prop_id: int, value: int) -> tuple[bool, int]:
    rt = stream._rt
    handle = stream._require_handle()
    val = ctypes.c_uint64(int(value))
    status = rt.lib.oniStreamSetProperty(
        handle, int(prop_id), ctypes.byref(val), ctypes.sizeof(val)
    )
    if status == oni.ONI_STATUS_OK:
        return (True, int(status))
    val32 = ctypes.c_int32(int(value))
    status32 = rt.lib.oniStreamSetProperty(
        handle, int(prop_id), ctypes.byref(val32), ctypes.sizeof(val32)
    )
    return (status32 == oni.ONI_STATUS_OK, int(status32))


# ---------------------------------------------------------------------------
# Experiment 1: Sonix SN9C29x UVC XU Read-Only Audit & Dim-Light 720p FPS Unlock
# ---------------------------------------------------------------------------


def run_exp1_sonix_xu_and_dim_fps_unlock(
    uvc_device: str | None = None,
    frames_per_blc: int = 25,
) -> dict[str, Any]:
    """Audit Sonix SN9C29x XU Unit 3 (strictly read-only) and probe 720p dim-light FPS unlock."""
    dev_path = uvc_device
    if dev_path is None:
        discovered = discover_orbbec_uvc_device()
        dev_path = discovered if isinstance(discovered, str) else "/dev/orbbec-rgb-0"

    xu_audit: dict[str, Any] = {
        "device": dev_path,
        "unit_id": SONIX_XU_UNIT_ID,
        "guid": SONIX_XU_GUID,
        "ioctl_code_hex": f"0x{UVCIOC_CTRL_QUERY:08x}",
        "struct_size_bytes": ctypes.sizeof(UvcXuControlQuery),
        "strictly_read_only": True,
        "write_queries_issued": 0,
        "selectors": {},
    }

    # --- Part 1A: Strictly Read-Only UVC Extension Unit Enumeration ---
    fd = os.open(dev_path, os.O_RDWR | os.O_NONBLOCK)
    try:
        for sel in SONIX_XU_SELECTORS:
            sel_rec: dict[str, Any] = {
                "selector": sel,
                "hint": SONIX_XU_SELECTOR_HINTS.get(sel, "Unmapped / vendor reserved"),
                "present": False,
                "length_bytes": None,
                "info": None,
                "values": {},
                "errors": {},
            }

            # 1. UVC_GET_LEN (2-byte little-endian uint16)
            try:
                raw_len = uvc_xu_readonly_query(fd, SONIX_XU_UNIT_ID, sel, UVC_GET_LEN, 2)
                ctrl_len = int.from_bytes(raw_len, byteorder="little", signed=False)
                sel_rec["present"] = True
                sel_rec["length_bytes"] = ctrl_len
            except OSError as exc:
                sel_rec["errors"]["GET_LEN"] = f"errno={exc.errno} ({exc.strerror})"
                xu_audit["selectors"][str(sel)] = sel_rec
                continue

            # 2. UVC_GET_INFO (1-byte bitmask)
            try:
                raw_info = uvc_xu_readonly_query(fd, SONIX_XU_UNIT_ID, sel, UVC_GET_INFO, 1)
                sel_rec["info"] = decode_uvc_get_info(raw_info[0])
            except OSError as exc:
                sel_rec["errors"]["GET_INFO"] = f"errno={exc.errno} ({exc.strerror})"

            # 3. UVC_GET_CUR / DEF / MIN / MAX / RES (strictly read-only!)
            if 1 <= ctrl_len <= 64:
                for q_name, q_code in (
                    ("GET_CUR", UVC_GET_CUR),
                    ("GET_DEF", UVC_GET_DEF),
                    ("GET_MIN", UVC_GET_MIN),
                    ("GET_MAX", UVC_GET_MAX),
                    ("GET_RES", UVC_GET_RES),
                ):
                    try:
                        data = uvc_xu_readonly_query(
                            fd, SONIX_XU_UNIT_ID, sel, q_code, ctrl_len
                        )
                        sel_rec["values"][q_name] = {
                            "hex": data.hex(" "),
                            "bytes": list(data),
                        }
                    except OSError as exc:
                        sel_rec["errors"][q_name] = f"errno={exc.errno} ({exc.strerror})"

            xu_audit["selectors"][str(sel)] = sel_rec
    finally:
        os.close(fd)

    # --- Part 1B: Dim-Room UVC Auto-Exposure 720p MJPG FPS Unlock Probe ---
    v4l2_ctrls_text = ""
    if shutil.which("v4l2-ctl") is not None:
        proc = subprocess.run(
            ["v4l2-ctl", "-d", dev_path, "--list-ctrls-menus"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        v4l2_ctrls_text = proc.stdout.strip()

    # Determine original backlight_compensation value (default 1)
    orig_blc = 1
    for line in v4l2_ctrls_text.splitlines():
        if "backlight_compensation" in line and "value=" in line:
            try:
                orig_blc = int(line.split("value=")[1].split()[0])
            except (IndexError, ValueError):
                orig_blc = 1

    # Request VIDIOC_S_PARM 30 fps via v4l2-ctl
    parm_before = ""
    parm_after_set30 = ""
    if shutil.which("v4l2-ctl") is not None:
        parm_before = subprocess.run(
            ["v4l2-ctl", "-d", dev_path, "--get-parm"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        ).stdout.strip()
        subprocess.run(
            ["v4l2-ctl", "-d", dev_path, "--set-parm=30"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        parm_after_set30 = subprocess.run(
            ["v4l2-ctl", "-d", dev_path, "--get-parm"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        ).stdout.strip()

    blc_sweep: dict[str, dict[str, Any]] = {}
    unlocked_30fps_value: int | None = None

    cap = cv2.VideoCapture(dev_path, cv2.CAP_V4L2)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open UVC RGB camera {dev_path}")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
        actual_fourcc = "".join(
            chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)
        )

        # Explicitly set VIDIOC_S_PARM=30 after format negotiation too
        if shutil.which("v4l2-ctl") is not None:
            subprocess.run(
                ["v4l2-ctl", "-d", dev_path, "--set-parm=30"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )

        for blc_val in (0, 1, 2, 3):
            set_ok = False
            if shutil.which("v4l2-ctl") is not None:
                p_set = subprocess.run(
                    [
                        "v4l2-ctl",
                        "-d",
                        dev_path,
                        f"--set-ctrl=backlight_compensation={blc_val}",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=3,
                    check=False,
                )
                set_ok = p_set.returncode == 0

            # Warmup / AE settle: drain frames for at least 0.5s and 6 frames
            t_warm = time.monotonic()
            warm_n = 0
            while warm_n < 6 or (time.monotonic() - t_warm) < 0.5:
                ok_w, _ = cap.read()
                if ok_w:
                    warm_n += 1
                if warm_n >= 20 or (time.monotonic() - t_warm) > 2.5:
                    break

            ts_ns: list[int] = []
            luma_means: list[float] = []
            luma_p95s: list[float] = []
            for _ in range(frames_per_blc):
                ok_f, bgr = cap.read()
                t_now = time.monotonic_ns()
                if not ok_f or bgr is None:
                    continue
                ts_ns.append(t_now)
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                luma_means.append(float(np.mean(gray)))
                luma_p95s.append(float(np.percentile(gray, 95)))

            timing = compute_interval_stats(ts_ns)
            mean_luma = float(np.mean(luma_means)) if luma_means else None
            p95_luma = float(np.mean(luma_p95s)) if luma_p95s else None

            blc_sweep[str(blc_val)] = {
                "backlight_compensation": blc_val,
                "v4l2_set_ok": set_ok,
                "actual_resolution": [actual_w, actual_h],
                "actual_fourcc": actual_fourcc,
                "brightness_mean_luma": round(mean_luma, 2) if mean_luma is not None else None,
                "brightness_p95_luma": round(p95_luma, 2) if p95_luma is not None else None,
                **timing,
            }

            if blc_val == 0 and timing["actual_fps"] >= 24.0:
                unlocked_30fps_value = 0
    finally:
        cap.release()
        # Restore default backlight_compensation (1) unless 0 cleanly unlocked 30 FPS
        target_restore = 0 if unlocked_30fps_value == 0 else orig_blc
        if shutil.which("v4l2-ctl") is not None:
            subprocess.run(
                [
                    "v4l2-ctl",
                    "-d",
                    dev_path,
                    f"--set-ctrl=backlight_compensation={target_restore}",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )

    fps_blc0 = blc_sweep.get("0", {}).get("actual_fps", 0.0)
    fps_blc1 = blc_sweep.get("1", {}).get("actual_fps", 0.0)
    fps_boost = round(fps_blc0 / max(fps_blc1, 1e-6), 2) if fps_blc1 else None

    return {
        "sonix_xu_readonly_audit": xu_audit,
        "dim_light_720p_fps_unlock": {
            "device": dev_path,
            "requested_mode": "1280x720@30 MJPG",
            "original_backlight_compensation": orig_blc,
            "final_backlight_compensation_state": (
                0 if unlocked_30fps_value == 0 else orig_blc
            ),
            "unlocked_30fps_at_blc0": bool(unlocked_30fps_value == 0),
            "fps_blc0_vs_blc1_ratio": fps_boost,
            "vidioc_g_parm_before": parm_before,
            "vidioc_g_parm_after_set30": parm_after_set30,
            "v4l2_ctrls_menus": v4l2_ctrls_text,
            "backlight_compensation_sweep": blc_sweep,
        },
    }


# ---------------------------------------------------------------------------
# Experiment 2: True Command-to-Photon Pipeline Latency & Laser TDM Ceiling
# ---------------------------------------------------------------------------


def run_exp2_laser_pipeline_latency_and_tdm(cycles: int = 4) -> dict[str, Any]:
    """Measure exact USB ioctl -> dark photon & speckle recovery latency over N cycles."""
    rt = oni.get_openni2_runtime()
    dev = rt.open_device()
    ir_stream: oni.OpenNI2Stream | None = None
    try:
        # Ensure laser & APC are ON at start
        dev.set_property_uint64(oni.XN_MODULE_PROPERTY_APC_ENABLED, 1)
        dev.set_property_int(oni.OBEXTENSION_ID_LASER_EN, 1)

        ir_stream = dev.create_stream(oni.ONI_SENSOR_IR)
        ir_stream.set_video_mode(640, 480, 30, oni.ONI_PIXEL_FORMAT_GRAY16)
        ir_stream.set_mirroring(False)
        ir_stream.start()

        # Warm up 15 frames (~500 ms) so MX400 boot APC loop finishes cleanly
        warm_energies: list[float] = []
        for i in range(15):
            ir_u16, _ts, _idx, _fmt = ir_stream.read_frame_u16(timeout_ms=2000)
            if i >= 10:
                warm_energies.append(compute_ir_speckle_laplacian_energy(ir_u16))
        baseline_lap_on = float(np.mean(warm_energies))

        # Calibrate passive ambient 850nm room floor (laser OFF) so ambient room
        # texture + CMOS read noise does not mask true laser extinction.
        dev.set_property_uint64(oni.XN_MODULE_PROPERTY_APC_ENABLED, 0)
        dev.set_property_int(oni.OBEXTENSION_ID_LASER_EN, 0)
        dark_floor_samples: list[float] = []
        for i in range(8):
            if i % 2 == 0:
                dev.set_property_int(oni.OBEXTENSION_ID_LASER_EN, 0)
            ir_u16, _, _, _ = ir_stream.read_frame_u16(timeout_ms=1500)
            if i >= 4:
                dark_floor_samples.append(compute_ir_speckle_laplacian_energy(ir_u16))
        passive_lap_floor = float(np.min(dark_floor_samples))

        # Restore laser ON and let speckle fully stabilize before deterministic cycles
        dev.set_property_uint64(oni.XN_MODULE_PROPERTY_APC_ENABLED, 1)
        dev.set_property_int(oni.OBEXTENSION_ID_LASER_EN, 1)
        for _ in range(6):
            ir_stream.read_frame_u16(timeout_ms=1500)

        excess_on = max(baseline_lap_on - passive_lap_floor, 1.0)
        dark_thresh = passive_lap_floor + 0.15 * excess_on
        recover_thresh = passive_lap_floor + 0.75 * excess_on

        cycle_records: list[dict[str, Any]] = []
        usb_off_ms_list: list[float] = []
        usb_on_ms_list: list[float] = []
        dark_ms_list: list[float] = []
        dark_stale_list: list[int] = []
        rec_ms_list: list[float] = []
        rec_frames_list: list[int] = []

        for cyc in range(cycles):
            # Confirm active baseline on 3 frames right before toggling OFF
            cyc_on_samples: list[float] = []
            for _ in range(3):
                ir_u16, _, _, _ = ir_stream.read_frame_u16(timeout_ms=1500)
                cyc_on_samples.append(compute_ir_speckle_laplacian_energy(ir_u16))
            cyc_lap_on = float(np.mean(cyc_on_samples))
            cyc_excess_on = max(cyc_lap_on - passive_lap_floor, 1.0)
            cyc_dark_thresh = passive_lap_floor + 0.15 * cyc_excess_on
            cyc_rec_thresh = passive_lap_floor + 0.75 * cyc_excess_on

            # --- Transition 1: ON -> OFF ---
            t0_ns = time.monotonic_ns()
            dev.set_property_uint64(oni.XN_MODULE_PROPERTY_APC_ENABLED, 0)
            dev.set_property_int(oni.OBEXTENSION_ID_LASER_EN, 0)
            t_off_ioctl_ns = time.monotonic_ns()
            usb_off_ms = (t_off_ioctl_ns - t0_ns) / 1e6

            off_trace: list[dict[str, Any]] = []
            dark_ms: float | None = None
            stale_before_dark: int | None = None
            post_dark_confirm = 0

            for seq in range(16):
                ir_u16, dev_ts_us, fidx, _ = ir_stream.read_frame_u16(timeout_ms=1500)
                t_f_ns = time.monotonic_ns()
                elapsed_ms = (t_f_ns - t0_ns) / 1e6
                lap_e = compute_ir_speckle_laplacian_energy(ir_u16)
                raw_ratio = lap_e / max(cyc_lap_on, 1e-6)
                excess_ratio = max(0.0, lap_e - passive_lap_floor) / cyc_excess_on
                off_trace.append(
                    {
                        "seq": seq,
                        "elapsed_ms": round(elapsed_ms, 3),
                        "device_timestamp_us": int(dev_ts_us),
                        "frame_index": int(fidx),
                        "lapE": round(lap_e, 3),
                        "lapE_ratio": round(raw_ratio, 4),
                        "excess_speckle_ratio": round(excess_ratio, 4),
                    }
                )
                if dark_ms is None and lap_e < cyc_dark_thresh:
                    dark_ms = elapsed_ms
                    stale_before_dark = seq
                elif dark_ms is not None:
                    # Keep MX400 firmware watchdog (~130 ms) suppressed during confirm frames
                    dev.set_property_int(oni.OBEXTENSION_ID_LASER_EN, 0)
                    post_dark_confirm += 1
                    if post_dark_confirm >= 2:
                        break
                elif seq >= 3:
                    dev.set_property_int(oni.OBEXTENSION_ID_LASER_EN, 0)

            # --- Transition 2: OFF -> ON ---
            t1_ns = time.monotonic_ns()
            dev.set_property_uint64(oni.XN_MODULE_PROPERTY_APC_ENABLED, 1)
            dev.set_property_int(oni.OBEXTENSION_ID_LASER_EN, 1)
            t_on_ioctl_ns = time.monotonic_ns()
            usb_on_ms = (t_on_ioctl_ns - t1_ns) / 1e6

            on_trace: list[dict[str, Any]] = []
            rec_ms: float | None = None
            frames_to_rec: int | None = None
            post_rec_confirm = 0

            for seq in range(16):
                ir_u16, dev_ts_us, fidx, _ = ir_stream.read_frame_u16(timeout_ms=1500)
                t_f_ns = time.monotonic_ns()
                elapsed_ms = (t_f_ns - t1_ns) / 1e6
                lap_e = compute_ir_speckle_laplacian_energy(ir_u16)
                raw_ratio = lap_e / max(cyc_lap_on, 1e-6)
                excess_ratio = max(0.0, lap_e - passive_lap_floor) / cyc_excess_on
                on_trace.append(
                    {
                        "seq": seq,
                        "elapsed_ms": round(elapsed_ms, 3),
                        "device_timestamp_us": int(dev_ts_us),
                        "frame_index": int(fidx),
                        "lapE": round(lap_e, 3),
                        "lapE_ratio": round(raw_ratio, 4),
                        "excess_speckle_ratio": round(excess_ratio, 4),
                    }
                )
                if rec_ms is None and lap_e > cyc_rec_thresh:
                    rec_ms = elapsed_ms
                    frames_to_rec = seq + 1  # 1-indexed arrival frame achieving recovery
                elif rec_ms is not None:
                    post_rec_confirm += 1
                    if post_rec_confirm >= 2:
                        break

            usb_off_ms_list.append(usb_off_ms)
            usb_on_ms_list.append(usb_on_ms)
            if dark_ms is not None and stale_before_dark is not None:
                dark_ms_list.append(dark_ms)
                dark_stale_list.append(stale_before_dark)
            if rec_ms is not None and frames_to_rec is not None:
                rec_ms_list.append(rec_ms)
                rec_frames_list.append(frames_to_rec)

            cycle_records.append(
                {
                    "cycle": cyc + 1,
                    "cycle_baseline_lapE_on": round(cyc_lap_on, 3),
                    "usb_off_control_write_ms": round(usb_off_ms, 3),
                    "command_to_dark_photon_ms": round(dark_ms, 3) if dark_ms is not None else None,
                    "buffered_frames_before_effect": stale_before_dark,
                    "usb_on_control_write_ms": round(usb_on_ms, 3),
                    "command_to_speckle_recovery_ms": round(rec_ms, 3) if rec_ms is not None else None,
                    "frames_to_recovery": frames_to_rec,
                    "stale_dark_frames_before_recovery": (
                        frames_to_rec - 1 if frames_to_rec is not None else None
                    ),
                    "off_transition_trace": off_trace,
                    "on_transition_trace": on_trace,
                }
            )

        tdm_ceiling = compute_tdm_strobe_ceiling(dark_ms_list, rec_ms_list)

        return {
            "ir_mode": "640x480@30 GRAY16",
            "cycles_executed": cycles,
            "baseline_lapE_on": round(baseline_lap_on, 3),
            "passive_ambient_lapE_floor": round(passive_lap_floor, 3),
            "dark_threshold_lapE": round(dark_thresh, 3),
            "recovery_threshold_lapE": round(recover_thresh, 3),
            "detection_criterion": (
                "excess_speckle_ratio = (lapE - passive_floor) / (lapE_on - passive_floor); "
                "dark < 0.15, recovery > 0.75 (ambient room NIR floor calibrated prior to sweep)"
            ),
            "firmware_watchdog_note": (
                "MX400 firmware v5.8.22 auto-reignites the laser ~130 ms (~4 frames) after "
                "LASER_EN=0 unless LASER_EN=0 is periodically re-asserted during extended OFF dwell."
            ),
            "summary": {
                "usb_off_write_mean_ms": round(float(np.mean(usb_off_ms_list)), 3),
                "usb_on_write_mean_ms": round(float(np.mean(usb_on_ms_list)), 3),
                "command_to_dark_photon_mean_ms": (
                    round(float(np.mean(dark_ms_list)), 3) if dark_ms_list else None
                ),
                "command_to_dark_photon_min_ms": (
                    round(float(np.min(dark_ms_list)), 3) if dark_ms_list else None
                ),
                "command_to_dark_photon_max_ms": (
                    round(float(np.max(dark_ms_list)), 3) if dark_ms_list else None
                ),
                "buffered_frames_before_effect_mean": (
                    round(float(np.mean(dark_stale_list)), 2) if dark_stale_list else None
                ),
                "command_to_speckle_recovery_mean_ms": (
                    round(float(np.mean(rec_ms_list)), 3) if rec_ms_list else None
                ),
                "command_to_speckle_recovery_min_ms": (
                    round(float(np.min(rec_ms_list)), 3) if rec_ms_list else None
                ),
                "command_to_speckle_recovery_max_ms": (
                    round(float(np.max(rec_ms_list)), 3) if rec_ms_list else None
                ),
                "frames_to_recovery_mean": (
                    round(float(np.mean(rec_frames_list)), 2) if rec_frames_list else None
                ),
            },
            "two_camera_tdm_strobe_ceiling": tdm_ceiling,
            "cycles": cycle_records,
        }
    finally:
        try:
            dev.set_property_uint64(oni.XN_MODULE_PROPERTY_APC_ENABLED, 1)
            dev.set_property_int(oni.OBEXTENSION_ID_LASER_EN, 1)
        except Exception:
            pass
        if ir_stream is not None:
            try:
                ir_stream.destroy()
            except Exception:
                pass
        dev.close()
        time.sleep(0.15)


# ---------------------------------------------------------------------------
# Experiment 3: Hardware HOLE_FILTER & SOFTWARE_FILTER Edge Flying-Pixel Torture
# ---------------------------------------------------------------------------


def run_exp3_hole_and_software_filter_torture(
    frames_per_state: int = 12,
    drain_frames: int = 4,
) -> dict[str, Any]:
    """Toggle HOLE_FILTER (0x10801004) and SOFTWARE_FILTER (0x2080FF43) and audit edge artifacts."""
    rt = oni.get_openni2_runtime()
    dev = rt.open_device()
    ds: oni.OpenNI2Stream | None = None
    orig_hf: int | None = 1
    orig_sf: int | None = None

    def _capture_stack(stream: oni.OpenNI2Stream, n: int) -> NDArray[np.float32]:
        arrs: list[NDArray[np.float32]] = []
        for _ in range(n):
            raw_u16, _, _, _ = stream.read_frame_u16(timeout_ms=2000)
            arrs.append(raw_u16.astype(np.float32) * np.float32(0.1))
        return np.stack(arrs, axis=0)

    try:
        ds = dev.create_stream(oni.ONI_SENSOR_DEPTH)
        ds.set_video_mode(640, 480, 30, oni.ONI_PIXEL_FORMAT_DEPTH_100_UM)
        ds.set_mirroring(False)

        hf_ok, _hf_st, orig_hf_read = _stream_get_u64(ds, XN_STREAM_PROPERTY_HOLE_FILTER)
        sf_ok, _sf_st, orig_sf_read = _stream_get_u64(ds, XN_STREAM_PROPERTY_SOFTWARE_FILTER)
        orig_hf = orig_hf_read if hf_ok and orig_hf_read is not None else 1
        orig_sf = orig_sf_read if sf_ok else None

        ds.start()
        for _ in range(6):
            ds.read_frame_u16(timeout_ms=2000)

        # --- HOLE_FILTER = 1 (default) ---
        if orig_hf != 1:
            _stream_set_u64(ds, XN_STREAM_PROPERTY_HOLE_FILTER, 1)
            for _ in range(drain_frames):
                ds.read_frame_u16(timeout_ms=2000)
        _, _, hf1_readback = _stream_get_u64(ds, XN_STREAM_PROPERTY_HOLE_FILTER)
        stack_hf1 = _capture_stack(ds, frames_per_state)
        metrics_hf1 = analyze_edge_flying_pixels(stack_hf1)

        # --- HOLE_FILTER = 0 ---
        hf0_set_ok, hf0_set_st = _stream_set_u64(ds, XN_STREAM_PROPERTY_HOLE_FILTER, 0)
        _, _, hf0_readback = _stream_get_u64(ds, XN_STREAM_PROPERTY_HOLE_FILTER)
        for _ in range(drain_frames):
            ds.read_frame_u16(timeout_ms=2000)
        stack_hf0 = _capture_stack(ds, frames_per_state)
        metrics_hf0 = analyze_edge_flying_pixels(stack_hf0)

        # Restore HOLE_FILTER = orig_hf immediately
        hf_restore_ok, _ = _stream_set_u64(ds, XN_STREAM_PROPERTY_HOLE_FILTER, orig_hf)
        _, _, hf_restore_readback = _stream_get_u64(ds, XN_STREAM_PROPERTY_HOLE_FILTER)
        for _ in range(drain_frames):
            ds.read_frame_u16(timeout_ms=2000)

        # Compute HOLE_FILTER comparison deltas
        vr_hf1 = metrics_hf1["valid_ratio_mean"]
        vr_hf0 = metrics_hf0["valid_ratio_mean"]
        fp_hf1 = metrics_hf1["edge_flying_pixel_count_mean"]
        fp_hf0 = metrics_hf0["edge_flying_pixel_count_mean"]
        fp_delta = fp_hf0 - fp_hf1
        fp_red_pct = ((fp_hf1 - fp_hf0) / max(fp_hf1, 1e-6)) * 100.0 if fp_hf1 > 0 else 0.0

        # --- SOFTWARE_FILTER (0x2080FF43) probe ---
        sf_result: dict[str, Any] = {
            "property_id": f"0x{XN_STREAM_PROPERTY_SOFTWARE_FILTER:08x}",
            "initial_readable": sf_ok,
            "initial_value": orig_sf,
            "writable": False,
            "states": {},
            "restored": True,
        }
        if sf_ok and orig_sf is not None:
            # Capture baseline at orig_sf (same as HF=1 baseline)
            sf_result["states"][str(orig_sf)] = {
                "readback_value": orig_sf,
                "metrics": metrics_hf1,
            }
            test_sf_vals = [v for v in (0, 1) if v != orig_sf]
            for val in test_sf_vals:
                ok_set, st_set = _stream_set_u64(ds, XN_STREAM_PROPERTY_SOFTWARE_FILTER, val)
                _, _, rb_val = _stream_get_u64(ds, XN_STREAM_PROPERTY_SOFTWARE_FILTER)
                if ok_set and rb_val == val:
                    sf_result["writable"] = True
                    for _ in range(drain_frames):
                        ds.read_frame_u16(timeout_ms=2000)
                    st_stack = _capture_stack(ds, frames_per_state)
                    sf_result["states"][str(val)] = {
                        "set_ok": ok_set,
                        "set_status": st_set,
                        "readback_value": rb_val,
                        "metrics": analyze_edge_flying_pixels(st_stack),
                    }
                else:
                    sf_result["states"][str(val)] = {
                        "set_ok": ok_set,
                        "set_status": st_set,
                        "set_status_name": oni.ONI_STATUS_NAMES.get(st_set, f"0x{st_set:x}"),
                        "readback_value": rb_val,
                    }
            # Restore original SOFTWARE_FILTER
            ok_r, _ = _stream_set_u64(ds, XN_STREAM_PROPERTY_SOFTWARE_FILTER, orig_sf)
            _, _, rb_r = _stream_get_u64(ds, XN_STREAM_PROPERTY_SOFTWARE_FILTER)
            sf_result["restored"] = bool(rb_r == orig_sf)
            sf_result["restored_readback"] = rb_r
            if "0" in sf_result["states"] and "metrics" in sf_result["states"]["0"]:
                m_sf0 = sf_result["states"]["0"]["metrics"]
                m_sfo = sf_result["states"][str(orig_sf)]["metrics"]
                fp_sf0 = m_sf0["edge_flying_pixel_count_mean"]
                fp_sfo = m_sfo["edge_flying_pixel_count_mean"]
                sf_result["comparison_orig_vs_sf0"] = {
                    "valid_ratio_delta_pct_pts": round(
                        (m_sfo["valid_ratio_mean"] - m_sf0["valid_ratio_mean"]) * 100.0, 3
                    ),
                    "edge_flying_pixel_delta": round(fp_sfo - fp_sf0, 2),
                    "edge_flying_pixel_reduction_pct": round(
                        ((fp_sf0 - fp_sfo) / max(fp_sf0, 1e-6)) * 100.0, 2
                    ),
                }

        return {
            "depth_mode": "640x480@30 DEPTH_100_UM",
            "frames_per_state": frames_per_state,
            "hole_filter": {
                "property_id": f"0x{XN_STREAM_PROPERTY_HOLE_FILTER:08x}",
                "initial_value": orig_hf,
                "hf1_readback": hf1_readback,
                "hf0_set_ok": hf0_set_ok,
                "hf0_set_status": hf0_set_st,
                "hf0_readback": hf0_readback,
                "restored_ok": bool(hf_restore_ok and hf_restore_readback == orig_hf),
                "restored_readback": hf_restore_readback,
                "hole_filter_1_on": metrics_hf1,
                "hole_filter_0_off": metrics_hf0,
                "comparison_hf0_vs_hf1": {
                    "valid_ratio_delta": round(vr_hf0 - vr_hf1, 5),
                    "valid_ratio_delta_pct_pts": round((vr_hf0 - vr_hf1) * 100.0, 3),
                    "edge_flying_pixel_delta": round(fp_delta, 2),
                    "edge_flying_pixel_reduction_pct": round(fp_red_pct, 2),
                    "total_isolated_pixel_delta": round(
                        metrics_hf0["total_isolated_pixel_count_mean"]
                        - metrics_hf1["total_isolated_pixel_count_mean"],
                        2,
                    ),
                },
            },
            "software_filter": sf_result,
        }
    finally:
        if ds is not None:
            try:
                if orig_hf is not None:
                    _stream_set_u64(ds, XN_STREAM_PROPERTY_HOLE_FILTER, orig_hf)
                if orig_sf is not None:
                    _stream_set_u64(ds, XN_STREAM_PROPERTY_SOFTWARE_FILTER, orig_sf)
            except Exception:
                pass
            try:
                ds.destroy()
            except Exception:
                pass
        dev.close()
        time.sleep(0.15)


# ---------------------------------------------------------------------------
# Experiment 4: IR_GAIN (11) x IR_EXPOSURE (12) 2D HDR Depth Envelope Sweep
# ---------------------------------------------------------------------------


def run_exp4_hdr_ir_gain_exposure_sweep(
    gains: tuple[int, ...] = HDR_SWEEP_GAINS,
    exposures: tuple[int, ...] = HDR_SWEEP_EXPOSURES,
    settle_frames: int = 4,
    frames_per_point: int = 8,
) -> dict[str, Any]:
    """Sweep 3x4 (IR_GAIN, IR_EXPOSURE) grid and identify optimal 3-bracket HDR profiles."""
    rt = oni.get_openni2_runtime()
    dev = rt.open_device()
    ds: oni.OpenNI2Stream | None = None
    irs: oni.OpenNI2Stream | None = None

    orig_gain = dev.get_property_int(oni.OBEXTENSION_ID_IR_GAIN)
    orig_exp = dev.get_property_int(oni.OBEXTENSION_ID_IR_EXP)
    restore_gain = orig_gain if orig_gain is not None else 96
    restore_exp = orig_exp if orig_exp is not None else 1049

    try:
        # Ensure laser & APC are ON
        dev.set_property_uint64(oni.XN_MODULE_PROPERTY_APC_ENABLED, 1)
        dev.set_property_int(oni.OBEXTENSION_ID_LASER_EN, 1)

        ds = dev.create_stream(oni.ONI_SENSOR_DEPTH)
        ds.set_video_mode(640, 480, 30, oni.ONI_PIXEL_FORMAT_DEPTH_100_UM)
        ds.set_mirroring(False)
        ds.start()

        # Attempt concurrent IR stream for simultaneous saturation readout
        concurrent_ir = False
        try:
            irs = dev.create_stream(oni.ONI_SENSOR_IR)
            irs.set_video_mode(640, 480, 30, oni.ONI_PIXEL_FORMAT_GRAY16)
            irs.set_mirroring(False)
            irs.start()
            concurrent_ir = True
        except oni.OpenNI2Error:
            if irs is not None:
                irs.destroy()
                irs = None
            concurrent_ir = False

        # Raw capture storage per grid point so we can build a shared scene reference Z map
        captured_points: list[dict[str, Any]] = []
        valid_masks: dict[tuple[int, int], NDArray[np.bool_]] = {}
        median_depth_maps: list[NDArray[np.float32]] = []

        for g in gains:
            for e in exposures:
                set_g_ok = dev.set_property_int(oni.OBEXTENSION_ID_IR_GAIN, int(g))
                set_e_ok = dev.set_property_int(oni.OBEXTENSION_ID_IR_EXP, int(e))

                # Settle frames (MX400 double-buffers IR_GAIN/IR_EXP on next CMOS VSYNC!)
                for _ in range(settle_frames):
                    ds.read_frame_u16(timeout_ms=2000)
                    if concurrent_ir and irs is not None:
                        irs.read_frame_u16(timeout_ms=2000)

                # Read back AFTER VSYNC latch so readback reflects active CMOS registers
                rb_g = dev.get_property_int(oni.OBEXTENSION_ID_IR_GAIN)
                rb_e = dev.get_property_int(oni.OBEXTENSION_ID_IR_EXP)

                depth_frames: list[NDArray[np.float32]] = []
                for _ in range(frames_per_point):
                    raw_u16, _, _, _ = ds.read_frame_u16(timeout_ms=2000)
                    depth_frames.append(raw_u16.astype(np.float32) * np.float32(0.1))

                # Read 1 IR frame
                if concurrent_ir and irs is not None:
                    ir_u16, _, _, _ = irs.read_frame_u16(timeout_ms=2000)
                else:
                    # Ephemeral fallback
                    ds.stop()
                    tmp_ir = dev.create_stream(oni.ONI_SENSOR_IR)
                    try:
                        tmp_ir.set_video_mode(640, 480, 30, oni.ONI_PIXEL_FORMAT_GRAY16)
                        tmp_ir.set_mirroring(False)
                        tmp_ir.start()
                        tmp_ir.read_frame_u16(timeout_ms=1500)
                        ir_u16, _, _, _ = tmp_ir.read_frame_u16(timeout_ms=1500)
                    finally:
                        tmp_ir.destroy()
                        ds.start()

                stack = np.stack(depth_frames, axis=0)
                valid_stack = stack > 0.0
                # Majority-valid mask (>= half frames valid) represents stable scene recovery
                stable_valid = np.sum(valid_stack, axis=0) >= (frames_per_point // 2)
                always_valid = np.all(valid_stack, axis=0)

                # Pixel-wise temporal sigma on always-valid pixels
                if np.any(always_valid):
                    sigma_map = np.std(stack, axis=0, ddof=1)
                    med_sigma = float(np.median(sigma_map[always_valid]))
                    p90_sigma = float(np.percentile(sigma_map[always_valid], 90))
                else:
                    med_sigma = None
                    p90_sigma = None

                # Compute per-pixel median valid depth without All-NaN RuntimeWarnings
                any_valid_px = np.any(valid_stack, axis=0)
                med_d = np.zeros(stack.shape[1:], dtype=np.float32)
                if np.any(any_valid_px):
                    vals_sub = stack[:, any_valid_px]
                    vals_nan = np.where(vals_sub > 0.0, vals_sub, np.nan)
                    med_d[any_valid_px] = np.nanmedian(vals_nan, axis=0).astype(np.float32)
                median_depth_maps.append(med_d)

                # IR saturation metrics (10-bit CMOS: 0..1023, saturated >= 1015)
                ir_sat_pct = float(np.mean(ir_u16 >= 1015)) * 100.0
                ir_mean = float(np.mean(ir_u16))
                ir_p99 = float(np.percentile(ir_u16, 99))
                ir_max = int(np.max(ir_u16))

                valid_masks[(int(g), int(e))] = stable_valid
                captured_points.append(
                    {
                        "ir_gain": int(g),
                        "ir_exposure": int(e),
                        "set_gain_ok": set_g_ok,
                        "set_exposure_ok": set_e_ok,
                        "readback_gain": rb_g,
                        "readback_exposure": rb_e,
                        "depth_valid_ratio": round(float(np.mean(valid_stack)), 5),
                        "stable_valid_ratio": round(float(np.mean(stable_valid)), 5),
                        "always_valid_ratio": round(float(np.mean(always_valid)), 5),
                        "pixel_temporal_sigma_mm": (
                            round(med_sigma, 4) if med_sigma is not None else None
                        ),
                        "pixel_temporal_sigma_p90_mm": (
                            round(p90_sigma, 4) if p90_sigma is not None else None
                        ),
                        "ir_saturated_pixel_pct": round(ir_sat_pct, 4),
                        "ir_mean_u16": round(ir_mean, 2),
                        "ir_p99_u16": round(ir_p99, 2),
                        "ir_max_u16": ir_max,
                        "_stable_valid": stable_valid,
                    }
                )

        # Build shared reference scene depth map from union of all grid points
        ref_stack = np.stack(median_depth_maps, axis=0)
        any_ref_px = np.any(ref_stack > 0.0, axis=0)
        z_ref = np.zeros(ref_stack.shape[1:], dtype=np.float32)
        if np.any(any_ref_px):
            ref_sub = ref_stack[:, any_ref_px]
            ref_nan = np.where(ref_sub > 0.0, ref_sub, np.nan)
            z_ref[any_ref_px] = np.nanmedian(ref_nan, axis=0).astype(np.float32)

        near_zone_ref = (z_ref > 0.0) & (z_ref < 1200.0)
        mid_zone_ref = (z_ref >= 1200.0) & (z_ref <= 2500.0)
        far_zone_ref = z_ref > 2500.0

        near_ref_px = int(np.count_nonzero(near_zone_ref))
        mid_ref_px = int(np.count_nonzero(mid_zone_ref))
        far_ref_px = int(np.count_nonzero(far_zone_ref))

        grid_out: list[dict[str, Any]] = []
        for pt in captured_points:
            sv = pt.pop("_stable_valid")
            near_vr = (
                round(float(np.mean(sv[near_zone_ref])), 5) if near_ref_px >= 50 else None
            )
            mid_vr = round(float(np.mean(sv[mid_zone_ref])), 5) if mid_ref_px >= 50 else None
            far_vr = round(float(np.mean(sv[far_zone_ref])), 5) if far_ref_px >= 50 else None
            pt["near_zone_valid_ratio"] = near_vr
            pt["mid_zone_valid_ratio"] = mid_vr
            pt["far_zone_valid_ratio"] = far_vr
            grid_out.append(pt)

        brackets = select_hdr_depth_brackets(grid_out, valid_masks)

        # Detect CMOS high-gain blackout cliff (e.g. gain=192 analog gain register overflow)
        high_gain_pts = [p for p in grid_out if int(p["ir_gain"]) >= 192]
        gain_192_blackout = bool(
            high_gain_pts
            and all(float(p["ir_mean_u16"]) < 5.0 for p in high_gain_pts)
        )

        # Restore factory IR gain & exposure and drain 3 VSYNC frames before readback verification
        dev.set_property_int(oni.OBEXTENSION_ID_IR_GAIN, restore_gain)
        dev.set_property_int(oni.OBEXTENSION_ID_IR_EXP, restore_exp)
        for _ in range(3):
            ds.read_frame_u16(timeout_ms=2000)
            if concurrent_ir and irs is not None:
                irs.read_frame_u16(timeout_ms=2000)
        final_rb_gain = dev.get_property_int(oni.OBEXTENSION_ID_IR_GAIN)
        final_rb_exp = dev.get_property_int(oni.OBEXTENSION_ID_IR_EXP)

        return {
            "grid_gains": list(gains),
            "grid_exposures": list(exposures),
            "frames_per_point": frames_per_point,
            "concurrent_ir_used": concurrent_ir,
            "cmos_vsync_double_buffered_note": (
                "OBEXTENSION_ID_IR_GAIN (11) and IR_EXP (12) latch on the next CMOS VSYNC "
                "frame boundary; immediate pre-VSYNC readback returns the previous frame's value."
            ),
            "gain_192_cmos_blackout_cliff_detected": gain_192_blackout,
            "factory_initial": {"ir_gain": restore_gain, "ir_exposure": restore_exp},
            "factory_restored": {
                "ir_gain": final_rb_gain,
                "ir_exposure": final_rb_exp,
                "verified": bool(
                    final_rb_gain == restore_gain and final_rb_exp == restore_exp
                ),
            },
            "reference_scene_zones_px": {
                "near_lt_1200mm": near_ref_px,
                "mid_1200_to_2500mm": mid_ref_px,
                "far_gt_2500mm": far_ref_px,
            },
            "grid_points": grid_out,
            "optimal_3bracket_hdr": brackets,
        }
    finally:
        try:
            dev.set_property_int(oni.OBEXTENSION_ID_IR_GAIN, restore_gain)
            dev.set_property_int(oni.OBEXTENSION_ID_IR_EXP, restore_exp)
        except Exception:
            pass
        if irs is not None:
            try:
                irs.destroy()
            except Exception:
                pass
        if ds is not None:
            try:
                ds.destroy()
            except Exception:
                pass
        dev.close()
        time.sleep(0.15)


# ---------------------------------------------------------------------------
# Experiment 5: Spatial Planarity Radial Warp & Grazing Incidence Angle Curve
# ---------------------------------------------------------------------------


def run_exp5_planar_radial_warp_and_grazing(n_frames: int = 16) -> dict[str, Any]:
    """Fuse 16 100um frames and quantify radial planar depth warp + grazing angle limits."""
    rt = oni.get_openni2_runtime()
    dev = rt.open_device()
    ds: oni.OpenNI2Stream | None = None
    try:
        ds = dev.create_stream(oni.ONI_SENSOR_DEPTH)
        ds.set_video_mode(640, 480, 30, oni.ONI_PIXEL_FORMAT_DEPTH_100_UM)
        ds.set_mirroring(False)
        intr = ds.get_intrinsics(640, 480)
        ds.start()

        for _ in range(6):
            ds.read_frame_u16(timeout_ms=2000)

        frames: list[NDArray[np.float64]] = []
        for _ in range(n_frames):
            raw_u16, _, _, _ = ds.read_frame_u16(timeout_ms=2000)
            frames.append(raw_u16.astype(np.float64) * 0.1)

        stack = np.stack(frames, axis=0)
        valid_counts = np.sum(stack > 0.0, axis=0)
        # Keep pixels valid in at least 75% of frames to suppress transient edge noise
        min_req = max(1, int(math.ceil(0.75 * n_frames)))
        sum_depth = np.sum(np.where(stack > 0.0, stack, 0.0), axis=0)
        fused_depth = np.where(
            valid_counts >= min_req,
            sum_depth / np.maximum(valid_counts, 1),
            0.0,
        )

        radial_warp = analyze_planar_radial_warp(
            fused_depth,
            fx=intr.fx,
            fy=intr.fy,
            cx=intr.cx,
            cy=intr.cy,
            inlier_thresh_mm=20.0,
            ransac_iters=400,
            seed=42,
        )
        grazing = analyze_grazing_incidence_curve(
            fused_depth,
            fx=intr.fx,
            fy=intr.fy,
            cx=intr.cx,
            cy=intr.cy,
            patch_size=7,
            stride=4,
        )

        return {
            "frames_fused": n_frames,
            "fused_valid_ratio": round(float(np.mean(fused_depth > 0.0)), 5),
            "intrinsics": {
                "fx": round(float(intr.fx), 3),
                "fy": round(float(intr.fy), 3),
                "cx": round(float(intr.cx), 3),
                "cy": round(float(intr.cy), 3),
                "width": int(intr.width),
                "height": int(intr.height),
            },
            "planar_radial_warp": radial_warp,
            "grazing_incidence_curve": grazing,
        }
    finally:
        if ds is not None:
            try:
                ds.destroy()
            except Exception:
                pass
        dev.close()
        time.sleep(0.15)


# ---------------------------------------------------------------------------
# Experiment 6: Dual-Mic ALSA Audio Crosstalk & xHCI Overrun Under Max USB 2.0 Load
# ---------------------------------------------------------------------------


def _capture_alsa_timed(
    alsa_dev: str,
    duration_s: float = 1.0,
    sample_rate: int = 16000,
) -> tuple[NDArray[np.int16], float, str]:
    """Capture exact stereo PCM via ``arecord`` with wall-clock timing & stderr audit."""
    num_frames = int(round(duration_s * sample_rate))
    num_bytes = num_frames * 4  # 2ch * S16_LE
    cmd = [
        "arecord",
        "-D",
        alsa_dev,
        "-f",
        "S16_LE",
        "-c",
        "2",
        "-r",
        str(sample_rate),
        "-t",
        "raw",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    chunks: list[bytes] = []
    bytes_read = 0
    t_first_byte: float | None = None
    t_start = time.monotonic()
    deadline = t_start + duration_s + 4.0

    try:
        assert proc.stdout is not None
        fd = proc.stdout.fileno()
        while bytes_read < num_bytes:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise TimeoutError(
                    f"Timed out capturing {duration_s}s from {alsa_dev} "
                    f"({bytes_read}/{num_bytes} bytes)"
                )
            ready, _, _ = select.select([fd], [], [], rem)
            if not ready:
                continue
            data = os.read(fd, min(65536, num_bytes - bytes_read))
            if not data:
                break
            if t_first_byte is None:
                t_first_byte = time.monotonic()
            chunks.append(data)
            bytes_read += len(data)
        t_end = time.monotonic()
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=1.0)

    stderr_text = ""
    if proc.stderr is not None:
        try:
            stderr_text = proc.stderr.read().decode("utf-8", errors="ignore")
        except OSError:
            pass
        proc.stderr.close()
    if proc.stdout is not None:
        proc.stdout.close()

    raw = b"".join(chunks)
    if len(raw) < num_bytes:
        raise RuntimeError(
            f"Short ALSA capture from {alsa_dev}: {len(raw)}/{num_bytes} bytes "
            f"(stderr={stderr_text.strip()!r})"
        )

    wall_s = t_end - t_start
    samples = np.frombuffer(raw[:num_bytes], dtype="<i2").reshape(num_frames, 2).copy()
    return samples, wall_s, stderr_text


def run_exp6_alsa_crosstalk_and_xhci_overrun(
    duration_s: float = 1.0,
    sample_rate: int = 16000,
    alsa_device: str | None = None,
) -> dict[str, Any]:
    """Audit ALSA hw:Pro,0 audio under USB Idle vs Max USB 2.0 Load (~37 MB/s)."""
    alsa_dev = alsa_device or discover_astra_audio_device() or "hw:Pro,0"

    # --- Phase 6A: USB Idle Capture ---
    samples_idle, wall_idle, stderr_idle = _capture_alsa_timed(
        alsa_dev, duration_s=duration_s, sample_rate=sample_rate
    )
    idle_metrics = analyze_audio_crosstalk_and_dropouts(
        samples_idle,
        sample_rate=sample_rate,
        wall_duration_s=wall_idle,
        expected_duration_s=duration_s,
        stderr_text=stderr_idle,
    )

    # --- Phase 6B: Max USB 2.0 Load Capture (Depth 640x480@30 + IR 640x480@30 + RGB 640x480@30) ---
    rt = oni.get_openni2_runtime()
    dev = rt.open_device()
    ds: oni.OpenNI2Stream | None = None
    irs: oni.OpenNI2Stream | None = None
    uvc: OrbbecUVCCamera | None = None

    stop_ev = threading.Event()
    depth_ts: list[int] = []
    ir_ts: list[int] = []
    rgb_ts: list[int] = []
    threads: list[threading.Thread] = []

    def _pump_oni(stream: oni.OpenNI2Stream, ts_out: list[int]) -> None:
        while not stop_ev.is_set():
            try:
                stream.read_frame_u16(timeout_ms=500)
                ts_out.append(time.monotonic_ns())
            except Exception:
                if stop_ev.is_set():
                    break

    def _pump_uvc(cam: OrbbecUVCCamera, ts_out: list[int]) -> None:
        last_idx = -1
        while not stop_ev.is_set():
            f = cam.get_latest(timeout_ms=200, copy=False)
            if f is not None and f.frame_index != last_idx:
                last_idx = f.frame_index
                ts_out.append(f.timestamp_ns)
            else:
                time.sleep(0.005)

    try:
        ds = dev.create_stream(oni.ONI_SENSOR_DEPTH)
        ds.set_video_mode(640, 480, 30, oni.ONI_PIXEL_FORMAT_DEPTH_100_UM)
        ds.set_mirroring(False)
        ds.start()

        irs = dev.create_stream(oni.ONI_SENSOR_IR)
        irs.set_video_mode(640, 480, 30, oni.ONI_PIXEL_FORMAT_GRAY16)
        irs.set_mirroring(False)
        irs.start()

        uvc = OrbbecUVCCamera(width=640, height=480, fps=30)
        uvc.start()

        for target, args in (
            (_pump_oni, (ds, depth_ts)),
            (_pump_oni, (irs, ir_ts)),
            (_pump_uvc, (uvc, rgb_ts)),
        ):
            t = threading.Thread(target=target, args=args, daemon=True)
            t.start()
            threads.append(t)

        # Let all 3 streams reach steady state for 0.6 s before recording audio
        time.sleep(0.6)
        # Mark window start indices
        d_start = len(depth_ts)
        i_start = len(ir_ts)
        r_start = len(rgb_ts)

        samples_load, wall_load, stderr_load = _capture_alsa_timed(
            alsa_dev, duration_s=duration_s, sample_rate=sample_rate
        )

        d_win = depth_ts[d_start:]
        i_win = ir_ts[i_start:]
        r_win = rgb_ts[r_start:]
    finally:
        stop_ev.set()
        for t in threads:
            t.join(timeout=1.5)
        if uvc is not None:
            try:
                uvc.stop()
            except Exception:
                pass
        if irs is not None:
            try:
                irs.destroy()
            except Exception:
                pass
        if ds is not None:
            try:
                ds.destroy()
            except Exception:
                pass
        dev.close()
        time.sleep(0.15)

    load_metrics = analyze_audio_crosstalk_and_dropouts(
        samples_load,
        sample_rate=sample_rate,
        wall_duration_s=wall_load,
        expected_duration_s=duration_s,
        stderr_text=stderr_load,
    )

    d_stats = compute_interval_stats(d_win)
    i_stats = compute_interval_stats(i_win)
    r_stats = compute_interval_stats(r_win)

    # Approximate logical USB payload MB/s during audio capture window
    d_mbps = (640 * 480 * 2 * d_stats["actual_fps"]) / 1e6
    i_mbps = (640 * 480 * 2 * i_stats["actual_fps"]) / 1e6
    r_mbps = (36540 * r_stats["actual_fps"]) / 1e6
    audio_mbps = (sample_rate * 4) / 1e6
    agg_mbps = d_mbps + i_mbps + r_mbps + audio_mbps

    idle_1k = idle_metrics["usb_sof_harmonics"].get("1000Hz", {})
    load_1k = load_metrics["usb_sof_harmonics"].get("1000Hz", {})
    delta_1k_peak_db = round(
        float(load_1k.get("peak_dbfs", -120.0)) - float(idle_1k.get("peak_dbfs", -120.0)),
        2,
    )
    delta_1k_snr_db = round(
        float(load_1k.get("tone_snr_db", 0.0)) - float(idle_1k.get("tone_snr_db", 0.0)),
        2,
    )
    delta_rms_db = round(
        float(load_metrics["rms_stereo_dbfs"]) - float(idle_metrics["rms_stereo_dbfs"]),
        2,
    )

    has_dropouts = (
        load_metrics["zero_run_dropouts"] > 0 or load_metrics["alsa_overrun_warnings"] > 0
    )
    has_1khz_whine = float(load_1k.get("tone_snr_db", 0.0)) > 12.0 and delta_1k_snr_db > 6.0

    if has_dropouts:
        verdict = "FAIL_OVERRUN_OR_DROPOUT"
    elif has_1khz_whine:
        verdict = "PASS_NO_DROPOUTS_DETECTABLE_1KHZ_SOF_WHINE"
    else:
        verdict = "PASS_ZERO_DROPOUTS_AND_NO_1KHZ_SOF_WHINE"

    return {
        "alsa_device": alsa_dev,
        "capture_duration_s": duration_s,
        "sample_rate_hz": sample_rate,
        "usb_idle": idle_metrics,
        "usb_max_load_37mbps": {
            "audio_metrics": load_metrics,
            "concurrent_video_load": {
                "depth_640x480_fps": d_stats["actual_fps"],
                "ir_640x480_fps": i_stats["actual_fps"],
                "rgb_640x480_mjpg_fps": r_stats["actual_fps"],
                "estimated_aggregate_usb_mbps": round(agg_mbps, 2),
            },
        },
        "delta_load_vs_idle": {
            "delta_rms_stereo_db": delta_rms_db,
            "delta_1khz_sof_peak_db": delta_1k_peak_db,
            "delta_1khz_sof_snr_db": delta_1k_snr_db,
            "zero_dropouts_under_load": not has_dropouts,
            "detectable_1khz_whine_induced": has_1khz_whine,
            "verdict": verdict,
        },
    }


# ---------------------------------------------------------------------------
# Top-level Orchestrator & Cached Report Loader
# ---------------------------------------------------------------------------


def synthesize_deep_water_summary(
    exp1: dict[str, Any],
    exp2: dict[str, Any],
    exp3: dict[str, Any],
    exp4: dict[str, Any],
    exp5: dict[str, Any],
    exp6: dict[str, Any],
) -> dict[str, Any]:
    """Synthesize high-density headline silicon findings across all 6 deep-water experiments."""
    xu_sels = exp1["sonix_xu_readonly_audit"]["selectors"]
    active_xu_sels = [int(k) for k, v in xu_sels.items() if v.get("present")]
    dim = exp1["dim_light_720p_fps_unlock"]
    blc0_fps = dim["backlight_compensation_sweep"].get("0", {}).get("actual_fps")
    blc1_fps = dim["backlight_compensation_sweep"].get("1", {}).get("actual_fps")

    e2_sum = exp2["summary"]
    tdm = exp2["two_camera_tdm_strobe_ceiling"]

    hf_cmp = exp3["hole_filter"]["comparison_hf0_vs_hf1"]
    hdr = exp4["optimal_3bracket_hdr"]
    warp = exp5["planar_radial_warp"]
    graz = exp5["grazing_incidence_curve"]
    aud = exp6["delta_load_vs_idle"]

    return {
        "exp1_sonix_xu_active_selectors": active_xu_sels,
        "exp1_720p_fps_blc0_vs_blc1": [blc0_fps, blc1_fps],
        "exp1_dim_light_30fps_unlocked": dim["unlocked_30fps_at_blc0"],
        "exp2_command_to_dark_photon_mean_ms": e2_sum["command_to_dark_photon_mean_ms"],
        "exp2_command_to_speckle_recovery_mean_ms": e2_sum["command_to_speckle_recovery_mean_ms"],
        "exp2_2cam_tdm_strict_per_camera_hz": tdm.get("strict_zero_overlap_per_camera_hz"),
        "exp2_2cam_tdm_conservative_per_camera_hz": tdm.get("conservative_per_camera_hz"),
        "exp3_hole_filter_off_flying_pixel_reduction_pct": hf_cmp[
            "edge_flying_pixel_reduction_pct"
        ],
        "exp3_hole_filter_off_valid_ratio_delta_pct_pts": hf_cmp[
            "valid_ratio_delta_pct_pts"
        ],
        "exp4_hdr_3bracket_union_valid_ratio": hdr.get("union_3bracket_valid_ratio"),
        "exp4_hdr_3bracket_gain_over_nominal_pct_pts": hdr.get(
            "absolute_coverage_gain_pct_pts"
        ),
        "exp5_planar_center_to_edge_warp_mm": warp.get("center_to_edge_warp_mm"),
        "exp5_max_usable_grazing_angle_deg": graz.get("max_usable_grazing_angle_deg"),
        "exp6_audio_usb_load_verdict": aud["verdict"],
        "exp6_delta_1khz_sof_snr_db": aud["delta_1khz_sof_snr_db"],
    }


def run_deep_water_torture(
    save_path: Path | None = DEFAULT_DEEP_WATER_REPORT_PATH,
) -> dict[str, Any]:
    """Execute all 6 deep-water bare-metal hardware torture experiments and cache JSON."""
    t0 = time.monotonic()

    exp1 = run_exp1_sonix_xu_and_dim_fps_unlock()
    exp2 = run_exp2_laser_pipeline_latency_and_tdm(cycles=4)
    exp3 = run_exp3_hole_and_software_filter_torture(frames_per_state=12)
    exp4 = run_exp4_hdr_ir_gain_exposure_sweep(
        gains=HDR_SWEEP_GAINS, exposures=HDR_SWEEP_EXPOSURES, frames_per_point=8
    )
    exp5 = run_exp5_planar_radial_warp_and_grazing(n_frames=16)
    exp6 = run_exp6_alsa_crosstalk_and_xhci_overrun(duration_s=1.0, sample_rate=16000)

    summary = synthesize_deep_water_summary(exp1, exp2, exp3, exp4, exp5, exp6)

    report = sanitize_json_payload(
        {
            "schema_version": "1.0.0",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "total_duration_s": round(time.monotonic() - t0, 2),
            "platform": sys.platform,
            "exp1_sonix_xu_and_dim_fps": exp1,
            "exp2_laser_pipeline_latency_tdm": exp2,
            "exp3_hole_software_filter_torture": exp3,
            "exp4_hdr_ir_gain_exposure_sweep": exp4,
            "exp5_planar_radial_warp_and_grazing": exp5,
            "exp6_alsa_crosstalk_xhci_overrun": exp6,
            "headline_summary": summary,
        }
    )

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return report


def load_cached_deep_water_report(
    path: Path | None = DEFAULT_DEEP_WATER_REPORT_PATH,
) -> dict[str, Any] | None:
    """Load the cached ``deep_water_limits_report.json`` dossier without touching USB."""
    target = Path(path) if path is not None else DEFAULT_DEEP_WATER_REPORT_PATH
    if not target.is_file():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


if __name__ == "__main__":
    res = run_deep_water_torture()
    print(f"Saved deep-water limits report to {DEFAULT_DEEP_WATER_REPORT_PATH}")
    print(f"Total duration: {res['total_duration_s']} s")
    print(json.dumps(res["headline_summary"], indent=2))
