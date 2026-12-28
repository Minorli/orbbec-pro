"""Vectorized 3D point cloud generation, RGB-D registration, PLY export & visualization."""

from __future__ import annotations

from pathlib import Path
import threading

import cv2
import numpy as np
from numpy.typing import NDArray

from orbbec_pro.types import (
    CameraIntrinsics,
    DepthFrame,
    IRFrame,
    PointCloudData,
    RGBFrame,
    SoundDOA,
    StereoExtrinsics,
    SyncedFrameBundle,
)

# Dark-slate canvas background (#0f172a in BGR)
_SLATE_BG_BGR = (42, 23, 15)
_PANEL_BG_BGR = (30, 18, 12)
_ACCENT_CYAN_BGR = (240, 200, 56)
_ACCENT_GREEN_BGR = (120, 220, 80)
_ACCENT_AMBER_BGR = (60, 190, 250)
_ACCENT_RED_BGR = (80, 90, 245)
_TEXT_PRIMARY_BGR = (242, 245, 248)
_TEXT_MUTED_BGR = (180, 172, 160)

_CLAHE_TLS = threading.local()


def _get_clahe(clip_limit: float, tile_grid_size: tuple[int, int] = (8, 8)) -> cv2.CLAHE:
    """Return a thread-local cached cv2.CLAHE instance to avoid per-frame C++ allocations."""
    cache: dict[tuple[float, tuple[int, int]], cv2.CLAHE] | None = getattr(
        _CLAHE_TLS, "cache", None
    )
    if cache is None:
        cache = {}
        _CLAHE_TLS.cache = cache
    key = (float(clip_limit), tile_grid_size)
    enhancer = cache.get(key)
    if enhancer is None:
        enhancer = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        cache[key] = enhancer
    return enhancer


def align_ir_to_depth_grid(
    ir_u16: NDArray[np.uint16], target_hw: tuple[int, int]
) -> NDArray[np.uint16]:
    """Align a uint16 IR frame onto a target (H, W) depth grid without 5:4 -> 4:3 vertical stretch.

    When ``ir_u16`` is native SXGA ``(1024, 1280)`` and ``target_hw`` has an exact 4:3 aspect
    ratio (e.g. ``(480, 640)`` or ``(240, 320)``), center-crops the active ``960x1280`` window
    ``ir_u16[32:992, :]`` before ``cv2.INTER_AREA`` resampling to eliminate the 16-pixel vertical
    offset/stretch between 5:4 SXGA IR and 4:3 VGA Depth.
    """
    th, tw = int(target_hw[0]), int(target_hw[1])
    if ir_u16.shape == (th, tw):
        return ir_u16
    if ir_u16.shape == (1024, 1280) and th * 4 == tw * 3:
        src = ir_u16[32:992, :]
        return cv2.resize(src, (tw, th), interpolation=cv2.INTER_AREA)
    return cv2.resize(ir_u16, (tw, th), interpolation=cv2.INTER_AREA)


def _match_intrinsics(intr: CameraIntrinsics, width: int, height: int) -> CameraIntrinsics:
    if intr.width == width and intr.height == height:
        return intr
    return intr.scaled(width, height)


def _synthesize_depth_colors_rgb(
    z_mm: NDArray[np.float32],
    min_mm: float = 400.0,
    max_mm: float = 4000.0,
) -> NDArray[np.uint8]:
    """Generate turbo depth-gradient RGB uint8 colors (near=warm/red, far=cool/blue)."""
    n = z_mm.shape[0]
    if n == 0:
        return np.empty((0, 3), dtype=np.uint8)
    span = max(float(max_mm - min_mm), 1e-6)
    norm = np.clip((float(max_mm) - z_mm.astype(np.float32, copy=False)) / span, 0.0, 1.0)
    gray = (norm * 255.0).astype(np.uint8).reshape(n, 1)
    bgr = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO).reshape(n, 3)
    return bgr[:, ::-1].copy()


def _project_depth_points_to_rgb(
    points_xyz_mm: NDArray[np.float32],
    rgb_intr: CameraIntrinsics,
    extrinsics: StereoExtrinsics,
    rgb_w: int,
    rgb_h: int,
) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int32]]:
    """Project 3D depth-frame points into RGB pixel coords.

    Returns (valid_point_indices, u_rgb, v_rgb) for points with Z_c > 1.0 mm
    landing inside [0, rgb_w) x [0, rgb_h).
    """
    n = points_xyz_mm.shape[0]
    if n == 0:
        empty = np.empty((0,), dtype=np.int32)
        return empty, empty, empty

    rot = np.asarray(extrinsics.rotation, dtype=np.float32)
    trans = np.asarray(extrinsics.translation_mm, dtype=np.float32)
    p_rgb = points_xyz_mm @ rot.T + trans

    zc = p_rgb[:, 2]
    front_idx = np.flatnonzero(zc > 1.0)
    if front_idx.size == 0:
        empty = np.empty((0,), dtype=np.int32)
        return empty, empty, empty

    p_front = p_rgb[front_idx]
    inv_z = 1.0 / p_front[:, 2]
    u_c = np.rint(np.float32(rgb_intr.fx) * p_front[:, 0] * inv_z + np.float32(rgb_intr.cx)).astype(
        np.int32
    )
    v_c = np.rint(np.float32(rgb_intr.fy) * p_front[:, 1] * inv_z + np.float32(rgb_intr.cy)).astype(
        np.int32
    )

    inside = (u_c >= 0) & (u_c < rgb_w) & (v_c >= 0) & (v_c < rgb_h)
    return front_idx[inside].astype(np.int32, copy=False), u_c[inside], v_c[inside]


def depth_to_pointcloud(
    depth: DepthFrame,
    rgb: RGBFrame | None = None,
    extrinsics: StereoExtrinsics | None = None,
    stride: int = 1,
    min_depth_mm: float = 250.0,
    max_depth_mm: float = 6000.0,
) -> PointCloudData:
    """Back-project a DepthFrame into a 3D metric point cloud (mm) with optional RGB coloring."""
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")

    depth_mm = depth.depth_mm
    h, w = depth_mm.shape
    intr = _match_intrinsics(depth.intrinsics, w, h)

    z_sub = depth_mm[::stride, ::stride]
    valid = (z_sub >= min_depth_mm) & (z_sub <= max_depth_mm) & np.isfinite(z_sub)
    v_idx, u_idx = np.nonzero(valid)

    if v_idx.size == 0:
        return PointCloudData(
            points_xyz_mm=np.empty((0, 3), dtype=np.float32),
            colors_rgb=np.empty((0, 3), dtype=np.uint8) if rgb is not None else None,
            uv_depth=np.empty((0, 2), dtype=np.int32),
        )

    u_px = (u_idx * stride).astype(np.int32)
    v_px = (v_idx * stride).astype(np.int32)
    z = z_sub[v_idx, u_idx].astype(np.float32, copy=False)

    fx = np.float32(intr.fx)
    fy = np.float32(intr.fy)
    cx = np.float32(intr.cx)
    cy = np.float32(intr.cy)

    x = (u_px.astype(np.float32) - cx) * z / fx
    y = (v_px.astype(np.float32) - cy) * z / fy

    points_xyz = np.empty((z.size, 3), dtype=np.float32)
    points_xyz[:, 0] = x
    points_xyz[:, 1] = y
    points_xyz[:, 2] = z

    uv_depth = np.empty((z.size, 2), dtype=np.int32)
    uv_depth[:, 0] = u_px
    uv_depth[:, 1] = v_px

    colors_rgb: NDArray[np.uint8] | None = None
    if rgb is not None:
        ext = extrinsics if extrinsics is not None else StereoExtrinsics.astra_pro_nominal()
        rgb_h, rgb_w = rgb.bgr.shape[:2]
        rgb_intr = _match_intrinsics(rgb.intrinsics, rgb_w, rgb_h)
        colors_rgb = np.full((z.size, 3), 128, dtype=np.uint8)
        hit_idx, u_c, v_c = _project_depth_points_to_rgb(
            points_xyz, rgb_intr, ext, rgb_w, rgb_h
        )
        if hit_idx.size > 0:
            colors_rgb[hit_idx] = rgb.bgr[v_c, u_c, ::-1]

    return PointCloudData(
        points_xyz_mm=points_xyz,
        colors_rgb=colors_rgb,
        uv_depth=uv_depth,
    )


def align_rgb_to_depth(
    depth: DepthFrame,
    rgb: RGBFrame,
    extrinsics: StereoExtrinsics | None = None,
) -> NDArray[np.uint8]:
    """Vectorized stereo registration mapping RGB colors onto the depth pixel grid (BGR uint8)."""
    depth_mm = depth.depth_mm
    h, w = depth_mm.shape
    out_bgr = np.zeros((h, w, 3), dtype=np.uint8)

    valid = (depth_mm > 0.0) & np.isfinite(depth_mm)
    v_px, u_px = np.nonzero(valid)
    if v_px.size == 0:
        return out_bgr

    intr = _match_intrinsics(depth.intrinsics, w, h)
    rgb_h, rgb_w = rgb.bgr.shape[:2]
    rgb_intr = _match_intrinsics(rgb.intrinsics, rgb_w, rgb_h)
    ext = extrinsics if extrinsics is not None else StereoExtrinsics.astra_pro_nominal()

    z = depth_mm[v_px, u_px].astype(np.float32, copy=False)
    points_xyz = np.empty((z.size, 3), dtype=np.float32)
    points_xyz[:, 0] = (u_px.astype(np.float32) - np.float32(intr.cx)) * z / np.float32(intr.fx)
    points_xyz[:, 1] = (v_px.astype(np.float32) - np.float32(intr.cy)) * z / np.float32(intr.fy)
    points_xyz[:, 2] = z

    hit_idx, u_c, v_c = _project_depth_points_to_rgb(points_xyz, rgb_intr, ext, rgb_w, rgb_h)
    if hit_idx.size > 0:
        out_bgr[v_px[hit_idx], u_px[hit_idx]] = rgb.bgr[v_c, u_c]

    return out_bgr


def colorize_depth(
    depth: DepthFrame,
    min_mm: float = 400.0,
    max_mm: float = 4000.0,
) -> NDArray[np.uint8]:
    """Colorize metric depth via cv2.COLORMAP_TURBO (near=warm/red, far=cool/blue, invalid=black)."""
    z = depth.depth_mm
    valid = (z > 0.0) & np.isfinite(z)
    span = max(float(max_mm - min_mm), 1e-6)
    norm = np.clip((float(max_mm) - np.where(valid, z, float(max_mm))) / span, 0.0, 1.0)
    gray = (norm * 255.0).astype(np.uint8)
    colored = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
    colored[~valid] = 0
    return colored


def normalize_ir_u8(ir: IRFrame, clahe: bool = True) -> NDArray[np.uint8]:
    """Robust 1.0%-99.5% percentile normalization of uint16 IR frame to uint8 grayscale."""
    arr = ir.ir_u16
    lo, hi = np.percentile(arr, [1.0, 99.5])
    if hi <= lo:
        out = np.zeros(arr.shape, dtype=np.uint8)
    else:
        norm = np.clip((arr.astype(np.float32) - float(lo)) / float(hi - lo), 0.0, 1.0)
        out = (norm * 255.0).astype(np.uint8)
    if clahe:
        out = _get_clahe(2.5, (8, 8)).apply(out)
    return out


def _ir_percentile_bounds(
    arr: NDArray[np.float32], p_lo: float, p_hi: float
) -> tuple[float, float]:
    """Fast percentile bounds with deterministic spatial stride for megapixel IR frames."""
    h, w = arr.shape
    step = 8 if (h >= 720 and w >= 720) else (4 if (h >= 360 and w >= 360) else 1)
    sample = arr[::step, ::step] if step > 1 else arr
    lo, hi = np.percentile(sample, [p_lo, p_hi])
    return float(lo), float(hi)


def _ir_stretch_gamma_u8(
    arr: NDArray[np.float32],
    p_lo: float,
    p_hi: float,
    gamma: float | None = None,
    min_span: float = 0.0,
) -> NDArray[np.uint8]:
    """Percentile stretch + optional gamma curve on float32 IR data -> uint8."""
    lo, hi = _ir_percentile_bounds(arr, p_lo, p_hi)
    span = hi - lo
    if span <= 0.0 and min_span <= 0.0:
        return np.zeros(arr.shape, dtype=np.uint8)
    denom = max(span, float(min_span), 1e-6)
    norm = cv2.subtract(arr, lo)
    cv2.multiply(norm, 1.0 / denom, dst=norm)
    cv2.threshold(norm, 0.0, 0.0, cv2.THRESH_TOZERO, dst=norm)
    cv2.threshold(norm, 1.0, 1.0, cv2.THRESH_TRUNC, dst=norm)
    if gamma is not None:
        cv2.pow(norm, float(gamma), dst=norm)
    return cv2.convertScaleAbs(norm, alpha=255.0)


def enhance_ir_frame(
    ir_u16: NDArray[np.uint16],
    mode: str = "soft",
    prev_accum_f32: NDArray[np.float32] | None = None,
) -> tuple[NDArray[np.uint8], NDArray[np.float32]]:
    """Enhance a 16-bit 850nm IR frame with temporal denoising and mode-specific tone mapping.

    Args:
        ir_u16: Raw 2D uint16 IR sensor frame ``(H, W)``.
        mode: Processing mode:
            - ``"soft"``: Edge-preserving 16-bit temporal denoising + smooth gamma (0.72).
            - ``"despeckle"``: Temporal denoising + active DOE laser speckle suppression
              (median + bilateral) + gamma (0.70) + subtle unsharp edge crispness.
            - ``"speckle"``: Raw DOE laser speckle inspection (percentile stretch + CLAHE).
        prev_accum_f32: Optional previous float32 temporal accumulator ``(H, W)``.

    Returns:
        ``(u8_gray_image, next_accum_f32)`` tuple.
    """
    arr = np.asarray(ir_u16)
    if arr.ndim != 2:
        raise ValueError(f"ir_u16 must be a 2D array, got shape {arr.shape}")

    cur = np.ascontiguousarray(arr, dtype=np.float32)

    if mode == "speckle":
        u8 = _ir_stretch_gamma_u8(cur, 1.0, 99.6, gamma=None, min_span=0.0)
        u8 = _get_clahe(2.2, (8, 8)).apply(u8)
        return u8, cur

    if mode not in ("soft", "despeckle"):
        raise ValueError(
            f"Unsupported IR mode {mode!r}; expected 'soft', 'despeckle', or 'speckle'"
        )

    # Step A: Edge-preserving 16-bit temporal denoising with adaptive motion gate
    if prev_accum_f32 is not None and prev_accum_f32.shape == cur.shape:
        prev = np.ascontiguousarray(prev_accum_f32, dtype=np.float32)
        diff = cv2.absdiff(cur, prev)
        thresh = cv2.multiply(prev, 0.25)
        cv2.max(thresh, 28.0, dst=thresh)
        moving = cv2.compare(diff, thresh, cv2.CMP_GE)
        accum = cv2.addWeighted(cur, 0.32, prev, 0.68, 0.0)
        cv2.copyTo(cur, moving, accum)
    else:
        accum = cur

    # Step B: Mode-specific spatial filtering & tone mapping
    if mode == "soft":
        u8 = _ir_stretch_gamma_u8(accum, 0.8, 99.6, gamma=0.72, min_span=16.0)
        return u8, accum

    # mode == "despeckle": suppress active DOE laser impulse peaks while keeping edges crisp
    ksize = 5 if accum.shape[0] >= 720 else 3
    if ksize == 5:
        # SIMD 16-bit histogram median is ~2x faster than float32 k=5 at SXGA (1280x1024)
        # while preserving full integer IR dynamic range (constant -0.5 bias cancels in stretch).
        med = cv2.medianBlur(accum.astype(np.uint16), 5).astype(np.float32)
    else:
        med = cv2.medianBlur(accum, 3)

    m_lo, m_hi = _ir_percentile_bounds(med, 1.0, 99.4)
    sigma_color = max(35.0, 0.04 * (m_hi - m_lo))
    smooth = cv2.bilateralFilter(med, d=5, sigmaColor=sigma_color, sigmaSpace=5.0)
    smooth_u8 = _ir_stretch_gamma_u8(smooth, 1.0, 99.4, gamma=0.70, min_span=16.0)
    blurred = cv2.GaussianBlur(smooth_u8, (0, 0), 1.2)
    crisp = cv2.addWeighted(smooth_u8, 1.15, blurred, -0.15, 0.0)
    return crisp, accum


def export_ply(
    pc: PointCloudData,
    path: str | Path,
    binary: bool = True,
) -> Path:
    """Export a PointCloudData to standard binary_little_endian or ASCII PLY."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pts = np.asarray(pc.points_xyz_mm, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points_xyz_mm must have shape (N, 3), got {pts.shape}")
    n = pts.shape[0]

    if pc.colors_rgb is not None:
        cols = np.asarray(pc.colors_rgb, dtype=np.uint8)
        if cols.shape != (n, 3):
            raise ValueError(f"colors_rgb must have shape ({n}, 3), got {cols.shape}")
    else:
        cols = _synthesize_depth_colors_rgb(pts[:, 2] if n > 0 else np.empty((0,), np.float32))

    fmt_line = "binary_little_endian 1.0" if binary else "ascii 1.0"
    header = (
        "ply\n"
        f"format {fmt_line}\n"
        "comment Generated by orbbec-pro\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )

    if binary:
        vertex_dtype = np.dtype(
            [
                ("x", "<f4"),
                ("y", "<f4"),
                ("z", "<f4"),
                ("r", "u1"),
                ("g", "u1"),
                ("b", "u1"),
            ]
        )
        verts = np.empty(n, dtype=vertex_dtype)
        if n > 0:
            verts["x"] = pts[:, 0]
            verts["y"] = pts[:, 1]
            verts["z"] = pts[:, 2]
            verts["r"] = cols[:, 0]
            verts["g"] = cols[:, 1]
            verts["b"] = cols[:, 2]
        with out_path.open("wb") as f:
            f.write(header.encode("ascii"))
            if n > 0:
                f.write(verts.tobytes())
    else:
        with out_path.open("w", encoding="ascii") as f:
            f.write(header)
            if n > 0:
                vertex_dtype = np.dtype(
                    [
                        ("x", "f4"),
                        ("y", "f4"),
                        ("z", "f4"),
                        ("r", "u1"),
                        ("g", "u1"),
                        ("b", "u1"),
                    ]
                )
                verts = np.empty(n, dtype=vertex_dtype)
                verts["x"] = pts[:, 0]
                verts["y"] = pts[:, 1]
                verts["z"] = pts[:, 2]
                verts["r"] = cols[:, 0]
                verts["g"] = cols[:, 1]
                verts["b"] = cols[:, 2]
                np.savetxt(
                    f,
                    verts,
                    fmt=["%.3f", "%.3f", "%.3f", "%d", "%d", "%d"],
                )

    return out_path


def _rotation_matrix_yaw_pitch(yaw_deg: float, pitch_deg: float) -> NDArray[np.float32]:
    yaw = np.deg2rad(yaw_deg)
    pitch = np.deg2rad(pitch_deg)
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    r_yaw = np.array(
        [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]],
        dtype=np.float32,
    )
    r_pitch = np.array(
        [[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]],
        dtype=np.float32,
    )
    return r_pitch @ r_yaw


def _draw_pill_label(
    img: NDArray[np.uint8],
    text: str,
    org: tuple[int, int],
    bg_color: tuple[int, int, int] = (20, 14, 10),
    fg_color: tuple[int, int, int] = _TEXT_PRIMARY_BGR,
    font_scale: float = 0.45,
    thickness: int = 1,
    alpha: float = 0.72,
    border_color: tuple[int, int, int] | None = None,
) -> tuple[int, int]:
    """Draw a semi-transparent rounded-feeling label box with crisp text; returns (w, h)."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad_x, pad_y = 8, 5
    x1, y1 = org
    x2 = min(img.shape[1] - 1, x1 + tw + pad_x * 2)
    y2 = min(img.shape[0] - 1, y1 + th + baseline + pad_y * 2)
    x1 = max(0, x1)
    y1 = max(0, y1)
    if x2 > x1 and y2 > y1:
        roi = img[y1:y2, x1:x2]
        overlay = np.full_like(roi, bg_color)
        cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)
        if border_color is not None:
            cv2.rectangle(img, (x1, y1), (x2 - 1, y2 - 1), border_color, 1, cv2.LINE_AA)
    cv2.putText(
        img,
        text,
        (x1 + pad_x, y1 + pad_y + th),
        font,
        font_scale,
        fg_color,
        thickness,
        cv2.LINE_AA,
    )
    return (x2 - x1, y2 - y1)


def render_pointcloud_isometric(
    pc: PointCloudData,
    width: int = 640,
    height: int = 480,
    yaw_deg: float = -28.0,
    pitch_deg: float = 18.0,
) -> NDArray[np.uint8]:
    """Headless pure NumPy/OpenCV Z-buffered 3D perspective point-cloud renderer (BGR uint8)."""
    canvas = np.full((height, width, 3), _SLATE_BG_BGR, dtype=np.uint8)

    # Subtle radial-like vignette gradient top->bottom for visual depth
    grad = np.linspace(1.12, 0.86, height, dtype=np.float32)[:, None, None]
    canvas = np.clip(canvas.astype(np.float32) * grad, 0, 255).astype(np.uint8)

    pts = np.asarray(pc.points_xyz_mm, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0:
        _draw_pill_label(
            canvas,
            "3D POINT CLOUD: NO VALID POINTS",
            (max(12, width // 2 - 135), height // 2 - 14),
            border_color=_ACCENT_AMBER_BGR,
        )
        return canvas

    finite_mask = np.isfinite(pts).all(axis=1)
    pts = pts[finite_mask]
    if pts.shape[0] == 0:
        return canvas

    if pc.colors_rgb is not None and pc.colors_rgb.shape[0] == finite_mask.shape[0]:
        cols_bgr = pc.colors_rgb[finite_mask, ::-1]
    else:
        cols_bgr = _synthesize_depth_colors_rgb(pts[:, 2])[:, ::-1]

    # Cap extremely dense clouds softly only if needed for crisp interactive framerate
    total_points = pts.shape[0]
    if total_points > 180_000:
        step = max(1, total_points // 150_000)
        pts = pts[::step]
        cols_bgr = cols_bgr[::step]

    # Robust scene centering and scale estimation
    p_low = np.percentile(pts, 2, axis=0)
    p_high = np.percentile(pts, 98, axis=0)
    center = 0.5 * (p_low + p_high)
    extents = np.maximum(p_high - p_low, 150.0)
    radius = float(0.5 * np.linalg.norm(extents))
    cam_dist = max(radius * 2.25, 650.0)
    focal = float(min(width, height)) * 0.96

    rot = _rotation_matrix_yaw_pitch(yaw_deg, pitch_deg)
    cx_img = width * 0.5
    cy_img = height * 0.52

    def _project_world(world_pts: NDArray[np.float32]) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
        cam = (world_pts - center) @ rot.T
        z_c = cam[:, 2] + cam_dist
        safe_z = np.where(z_c > 10.0, z_c, 10.0)
        u = focal * (cam[:, 0] / safe_z) + cx_img
        v = focal * (cam[:, 1] / safe_z) + cy_img
        return u, v, z_c

    # Reference floor grid underneath point cloud
    floor_y = float(p_high[1]) + float(extents[1]) * 0.08
    grid_half = max(float(max(extents[0], extents[2])) * 0.65, 350.0)
    grid_lines = 6
    grid_coords = np.linspace(-grid_half, grid_half, grid_lines + 1, dtype=np.float32)
    grid_color = (64, 44, 34)
    for g in grid_coords:
        seg_x = np.array(
            [
                [center[0] + g, floor_y, center[2] - grid_half],
                [center[0] + g, floor_y, center[2] + grid_half],
            ],
            dtype=np.float32,
        )
        seg_z = np.array(
            [
                [center[0] - grid_half, floor_y, center[2] + g],
                [center[0] + grid_half, floor_y, center[2] + g],
            ],
            dtype=np.float32,
        )
        for seg in (seg_x, seg_z):
            gu, gv, gz = _project_world(seg)
            if gz[0] > 20.0 and gz[1] > 20.0:
                cv2.line(
                    canvas,
                    (int(round(gu[0])), int(round(gv[0]))),
                    (int(round(gu[1])), int(round(gv[1]))),
                    grid_color,
                    1,
                    cv2.LINE_AA,
                )

    # Project cloud points and Z-sort back-to-front (painter's Z-buffer)
    u_f, v_f, z_cam = _project_world(pts)
    u_i = np.rint(u_f).astype(np.int32)
    v_i = np.rint(v_f).astype(np.int32)

    visible = (z_cam > 10.0) & (u_i >= 0) & (u_i < width - 1) & (v_i >= 0) & (v_i < height - 1)
    if np.any(visible):
        u_vis = u_i[visible]
        v_vis = v_i[visible]
        z_vis = z_cam[visible]
        c_vis = cols_bgr[visible]

        order = np.argsort(-z_vis, kind="mergesort")
        u_s = u_vis[order]
        v_s = v_vis[order]
        c_s = c_vis[order]

        # 2x2 splat back-to-front so closer points overwrite farther points
        canvas[v_s, u_s] = c_s
        canvas[v_s, u_s + 1] = c_s
        canvas[v_s + 1, u_s] = c_s
        canvas[v_s + 1, u_s + 1] = c_s

    # Orientation axis triad in bottom-left corner
    triad_origin = np.array([46, height - 44], dtype=np.float32)
    axis_len = 28.0
    axes_world = np.eye(3, dtype=np.float32)
    axes_cam = axes_world @ rot.T
    axis_specs = (
        ("X", axes_cam[0], (75, 85, 245)),
        ("Y", axes_cam[1], (90, 220, 110)),
        ("Z", axes_cam[2], (245, 180, 65)),
    )
    for label, vec, color in axis_specs:
        end_pt = (
            int(round(triad_origin[0] + vec[0] * axis_len)),
            int(round(triad_origin[1] + vec[1] * axis_len)),
        )
        start_pt = (int(triad_origin[0]), int(triad_origin[1]))
        cv2.line(canvas, start_pt, end_pt, color, 2, cv2.LINE_AA)
        cv2.putText(
            canvas,
            label,
            (end_pt[0] + 4, end_pt[1] + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            color,
            1,
            cv2.LINE_AA,
        )

    # Compact HUD telemetry badge
    z_min = float(p_low[2])
    z_max = float(p_high[2])
    _draw_pill_label(
        canvas,
        f"3D CLOUD | {total_points:,} pts | yaw {yaw_deg:+.0f} pitch {pitch_deg:+.0f} | Z {z_min:.0f}-{z_max:.0f}mm",
        (10, 10),
        font_scale=0.40,
        border_color=_ACCENT_CYAN_BGR,
    )
    return canvas


def _draw_doa_gauge(
    panel: NDArray[np.uint8],
    doa: SoundDOA,
) -> None:
    """Overlay a sleek semi-transparent semicircular azimuth gauge at bottom-center."""
    h, w = panel.shape[:2]
    cx = w // 2
    cy = h - 32
    radius = 68

    # Translucent backdrop panel
    bx1, by1 = cx - radius - 26, cy - radius - 34
    bx2, by2 = cx + radius + 26, h - 8
    roi = panel[by1:by2, bx1:bx2]
    bg = np.full_like(roi, (22, 14, 10))
    cv2.addWeighted(bg, 0.78, roi, 0.22, 0.0, dst=roi)
    cv2.rectangle(panel, (bx1, by1), (bx2 - 1, by2 - 1), _ACCENT_CYAN_BGR, 1, cv2.LINE_AA)

    # Semicircular arc (-90 deg = left, 0 deg = straight up, +90 deg = right)
    cv2.ellipse(
        panel,
        (cx, cy),
        (radius, radius),
        0,
        180,
        360,
        (95, 110, 125),
        2,
        cv2.LINE_AA,
    )
    cv2.ellipse(
        panel,
        (cx, cy),
        (radius - 16, radius - 16),
        0,
        180,
        360,
        (60, 70, 82),
        1,
        cv2.LINE_AA,
    )

    # Tick marks every 30 deg
    for deg in (-90, -60, -30, 0, 30, 60, 90):
        rad = np.deg2rad(deg)
        sin_a, cos_a = np.sin(rad), np.cos(rad)
        p_in = (int(round(cx + (radius - 7) * sin_a)), int(round(cy - (radius - 7) * cos_a)))
        p_out = (int(round(cx + (radius + 3) * sin_a)), int(round(cy - (radius + 3) * cos_a)))
        cv2.line(panel, p_in, p_out, _TEXT_MUTED_BGR, 1, cv2.LINE_AA)

    # Needle color tracks confidence
    conf = float(np.clip(doa.confidence, 0.0, 1.0))
    needle_col = _ACCENT_GREEN_BGR if conf >= 0.45 else _ACCENT_AMBER_BGR
    az = float(np.clip(doa.azimuth_deg, -90.0, 90.0))
    rad = np.deg2rad(az)
    tip = (
        int(round(cx + (radius - 4) * np.sin(rad))),
        int(round(cy - (radius - 4) * np.cos(rad))),
    )
    cv2.line(panel, (cx, cy), tip, needle_col, 3, cv2.LINE_AA)
    cv2.circle(panel, tip, 4, needle_col, -1, cv2.LINE_AA)
    cv2.circle(panel, (cx, cy), 4, _TEXT_PRIMARY_BGR, -1, cv2.LINE_AA)

    # Readouts
    cv2.putText(
        panel,
        f"DOA {az:+.1f} deg | conf {conf:.2f}",
        (bx1 + 8, by1 + 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        _TEXT_PRIMARY_BGR,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        f"TDOA {doa.tdoa_us:+.0f}us | {doa.dominant_freq_hz:.0f}Hz",
        (bx1 + 8, h - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        _TEXT_MUTED_BGR,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        "L",
        (cx - radius - 16, cy + 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        _TEXT_MUTED_BGR,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        "R",
        (cx + radius + 8, cy + 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        _TEXT_MUTED_BGR,
        1,
        cv2.LINE_AA,
    )


def _draw_depth_colorbar(
    panel: NDArray[np.uint8],
    min_mm: float = 400.0,
    max_mm: float = 4000.0,
) -> None:
    """Draw a compact vertical turbo colorbar on the right edge of the depth panel."""
    bar_w, bar_h = 14, 180
    x1 = panel.shape[1] - bar_w - 16
    y1 = 56
    grad = np.linspace(255, 0, bar_h, dtype=np.uint8)[:, None]
    bar = cv2.applyColorMap(np.repeat(grad, bar_w, axis=1), cv2.COLORMAP_TURBO)
    panel[y1 : y1 + bar_h, x1 : x1 + bar_w] = bar
    cv2.rectangle(panel, (x1, y1), (x1 + bar_w, y1 + bar_h), _TEXT_PRIMARY_BGR, 1)
    cv2.putText(
        panel,
        f"{min_mm / 1000:.1f}m",
        (x1 - 36, y1 + 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        _TEXT_PRIMARY_BGR,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        f"{max_mm / 1000:.1f}m",
        (x1 - 36, y1 + bar_h),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        _TEXT_PRIMARY_BGR,
        1,
        cv2.LINE_AA,
    )


def _resize_to_panel(img: NDArray[np.uint8], pw: int = 640, ph: int = 480) -> NDArray[np.uint8]:
    h, w = img.shape[:2]
    if h == ph and w == pw:
        return img.copy()
    interp = cv2.INTER_AREA if (w > pw or h > ph) else cv2.INTER_LINEAR
    return cv2.resize(img, (pw, ph), interpolation=interp)


def render_quad_dashboard(
    bundle: SyncedFrameBundle,
    pc: PointCloudData | None = None,
    doa: SoundDOA | None = None,
    title: str = "Orbbec Astra Pro Multi-Sensor Suite",
) -> NDArray[np.uint8]:
    """Composite 1280x960 (2x2 panels of 640x480) multi-sensor studio dashboard (BGR uint8)."""
    pw, ph = 640, 480
    dashboard = np.full((ph * 2, pw * 2, 3), _PANEL_BG_BGR, dtype=np.uint8)

    # --- Top-Left: HD RGB ---
    if bundle.rgb is not None:
        rgb_h, rgb_w = bundle.rgb.bgr.shape[:2]
        tl = _resize_to_panel(bundle.rgb.bgr, pw, ph)
        skew_txt = (
            f"skew {bundle.rgb_depth_skew_ms:+.1f}ms"
            if bundle.rgb_depth_skew_ms is not None
            else "skew N/A"
        )
        _draw_pill_label(
            tl,
            f"RGB {rgb_w}x{rgb_h} | {skew_txt}",
            (10, 42),
            font_scale=0.44,
            border_color=_ACCENT_CYAN_BGR,
        )
    else:
        tl = np.full((ph, pw, 3), _SLATE_BG_BGR, dtype=np.uint8)
        _draw_pill_label(
            tl,
            "RGB STREAM UNAVAILABLE",
            (pw // 2 - 110, ph // 2 - 14),
            border_color=_ACCENT_AMBER_BGR,
        )

    # --- Top-Right: Metric Depth Turbo Colormap ---
    depth_col = colorize_depth(bundle.depth, min_mm=400.0, max_mm=4000.0)
    tr = _resize_to_panel(depth_col, pw, ph)
    valid_vals = bundle.depth.depth_mm[bundle.depth.depth_mm > 0.0]
    dh, dw = bundle.depth.depth_mm.shape
    center_mm = float(bundle.depth.depth_mm[dh // 2, dw // 2])
    if valid_vals.size > 0:
        p10, p90 = np.percentile(valid_vals, [10, 90])
        stats_txt = (
            f"center {center_mm:.0f}mm | p10 {p10:.0f} / p90 {p90:.0f}mm"
            if center_mm > 0
            else f"center N/A | p10 {p10:.0f} / p90 {p90:.0f}mm"
        )
    else:
        stats_txt = "no valid depth"
    _draw_pill_label(
        tr,
        f"DEPTH [{bundle.depth.precision.value}] | valid {bundle.depth.valid_ratio * 100:.1f}%",
        (10, 42),
        font_scale=0.44,
        border_color=_ACCENT_CYAN_BGR,
    )
    _draw_pill_label(tr, stats_txt, (10, ph - 34), font_scale=0.41)
    _draw_depth_colorbar(tr, 400.0, 4000.0)

    # --- Bottom-Left: 850nm IR or Registered RGB-D Overlay ---
    if bundle.ir is not None:
        ir_u8 = normalize_ir_u8(bundle.ir, clahe=True)
        ir_bgr = cv2.cvtColor(ir_u8, cv2.COLOR_GRAY2BGR)
        bl = _resize_to_panel(ir_bgr, pw, ph)
        if bundle.ir.laser_enabled is True:
            ir_label = "850nm IR | LASER SPECKLE ON"
            border = _ACCENT_RED_BGR
        elif bundle.ir.laser_enabled is False:
            ir_label = "850nm IR | PASSIVE 850nm NIR"
            border = _ACCENT_GREEN_BGR
        else:
            ir_label = "850nm IR | CLAHE"
            border = _ACCENT_CYAN_BGR
        _draw_pill_label(bl, ir_label, (10, 10), font_scale=0.44, border_color=border)
    elif bundle.rgb is not None:
        aligned = align_rgb_to_depth(bundle.depth, bundle.rgb)
        blended = cv2.addWeighted(aligned, 0.5, depth_col, 0.5, 0.0)
        bl = _resize_to_panel(blended, pw, ph)
        _draw_pill_label(
            bl,
            "REGISTERED RGB-D OVERLAY (50/50)",
            (10, 10),
            font_scale=0.44,
            border_color=_ACCENT_GREEN_BGR,
        )
    else:
        bl = _resize_to_panel(depth_col, pw, ph)
        _draw_pill_label(
            bl,
            "IR / RGB UNAVAILABLE",
            (10, 10),
            font_scale=0.44,
            border_color=_ACCENT_AMBER_BGR,
        )

    # --- Bottom-Right: Isometric 3D Point Cloud + Optional DOA Gauge ---
    pc_use = (
        pc
        if pc is not None
        else depth_to_pointcloud(bundle.depth, rgb=bundle.rgb, stride=2)
    )
    br = render_pointcloud_isometric(pc_use, width=pw, height=ph)
    if doa is not None:
        _draw_doa_gauge(br, doa)

    # Assemble 2x2 grid
    dashboard[0:ph, 0:pw] = tl
    dashboard[0:ph, pw : pw * 2] = tr
    dashboard[ph : ph * 2, 0:pw] = bl
    dashboard[ph : ph * 2, pw : pw * 2] = br

    # Crisp panel dividers
    cv2.line(dashboard, (pw, 0), (pw, ph * 2), (72, 62, 52), 2)
    cv2.line(dashboard, (0, ph), (pw * 2, ph), (72, 62, 52), 2)

    # Top title banner
    banner_h = 34
    roi = dashboard[0:banner_h, 0 : pw * 2]
    banner_bg = np.full_like(roi, (22, 14, 10))
    cv2.addWeighted(banner_bg, 0.80, roi, 0.20, 0.0, dst=roi)
    cv2.putText(
        dashboard,
        title,
        (14, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        _TEXT_PRIMARY_BGR,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        dashboard,
        f"FRAME #{bundle.depth.frame_index}",
        (pw * 2 - 140, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        _ACCENT_CYAN_BGR,
        1,
        cv2.LINE_AA,
    )
    cv2.line(dashboard, (0, banner_h), (pw * 2, banner_h), _ACCENT_CYAN_BGR, 1)

    return dashboard
