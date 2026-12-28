"""3D spatial body/gesture tracking & structured-light 3D face anti-spoofing.

Implements:
- ``OneEuroFilter3D``: velocity-adaptive 3D low-pass smoother for metric coordinates.
- Metric RGB <-> Depth stereo coordinate mapping with iterative 2-step parallax refinement.
- ``BodyGestureTracker3D``: MediaPipe Tasks ``PoseLandmarker`` (v1.x) lifted into metric 3D
  coordinates with ergonomic 3D joint angles and spatial 3D gestures.
- ``FaceLivenessEngine3D``: bank-grade 5-cue 3D structured-light anti-spoofing gate
  (range/coverage, pose-invariant SVD plane residual, pose-invariant nose-to-cheek relief,
  bi-axial 2D quadratic convexity defeating bent-paper cylinders, and optional 850nm IR cue).
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from orbbec_pro.pointcloud import align_ir_to_depth_grid
from orbbec_pro.types import (
    BodyPose3D,
    CameraIntrinsics,
    DepthFrame,
    IRFrame,
    Joint3D,
    LivenessVerdict,
    StereoExtrinsics,
    SyncedFrameBundle,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Official MediaPipe Tasks model bundle registry & lazy cache manager
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    """Download & integrity specification for a cached vision model asset."""

    filename: str
    url: str
    min_bytes: int
    sha256: str | None = None


POSE_LANDMARKER_SPEC = ModelSpec(
    filename="pose_landmarker_lite.task",
    url=(
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
    ),
    min_bytes=1_000_000,
    sha256="59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
)

FACE_LANDMARKER_SPEC = ModelSpec(
    filename="face_landmarker.task",
    url=(
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/latest/face_landmarker.task"
    ),
    min_bytes=1_000_000,
    sha256="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
)


def default_model_cache_dir() -> Path:
    """Return workspace `.cache/models` if available, else `~/.cache/orbbec_pro/models`."""
    repo_cache = Path(__file__).resolve().parents[2] / ".cache" / "models"
    try:
        repo_cache.mkdir(parents=True, exist_ok=True)
        return repo_cache
    except OSError:
        home_cache = Path.home() / ".cache" / "orbbec_pro" / "models"
        home_cache.mkdir(parents=True, exist_ok=True)
        return home_cache


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_model_asset(
    spec: ModelSpec,
    model_dir: str | Path | None = None,
    *,
    allow_download: bool = True,
    timeout_s: float = 20.0,
) -> Path | None:
    """Locate or lazily download a MediaPipe `.task` model bundle into the cache.

    Returns ``None`` if unavailable (e.g. offline without a cached copy) so callers
    can activate OpenCV/geometric fallbacks gracefully.
    """
    cache_dir = Path(model_dir) if model_dir is not None else default_model_cache_dir()
    target = cache_dir / spec.filename

    def _is_valid(p: Path) -> bool:
        if not p.is_file():
            return False
        size = p.stat().st_size
        if size < spec.min_bytes:
            return False
        if spec.sha256 is not None:
            digest = _file_sha256(p)
            if digest != spec.sha256:
                # Upstream `latest` bundles may refresh; check zip magic before rejecting.
                with p.open("rb") as fh:
                    magic = fh.read(4)
                if magic[:2] != b"PK":
                    return False
                logger.warning(
                    "Model %s sha256=%s differs from pinned %s (valid zip archive; continuing).",
                    p.name,
                    digest,
                    spec.sha256,
                )
        return True

    if _is_valid(target):
        return target

    if not allow_download:
        return None

    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_suffix(target.suffix + ".tmp")
        req = urllib.request.Request(
            spec.url,
            headers={"User-Agent": "orbbec-pro/0.1"},
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp, tmp_path.open("wb") as out:
            while True:
                buf = resp.read(1 << 16)
                if not buf:
                    break
                out.write(buf)
        if not _is_valid(tmp_path):
            tmp_path.unlink(missing_ok=True)
            logger.warning("Downloaded model %s failed integrity check.", spec.filename)
            return None
        os.replace(tmp_path, target)
        return target
    except Exception as exc:  # pragma: no cover - network/offline fallback
        logger.warning("Could not download %s (%s); using fallback.", spec.filename, exc)
        return None


# ---------------------------------------------------------------------------
# 1. OneEuroFilter3D
# ---------------------------------------------------------------------------


class OneEuroFilter3D:
    """Velocity-adaptive 1-Euro low-pass filter for metric 3D (x_mm, y_mm, z_mm) trajectories.

    Reference: Casiez, Roussel, Vogel (CHI 2012), "1€ Filter: A Simple Speed-based Low-pass
    Filter for Noisy Input in Interactive Systems".
    """

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.015,
        d_cutoff: float = 1.0,
    ) -> None:
        if min_cutoff <= 0.0 or d_cutoff <= 0.0:
            raise ValueError("min_cutoff and d_cutoff must be strictly positive")
        if beta < 0.0:
            raise ValueError("beta must be non-negative")
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: NDArray[np.float64] | None = None
        self._dx_prev: NDArray[np.float64] | None = None
        self._t_prev: float | None = None

    @staticmethod
    def _alpha(dt: float, cutoff: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
        two_pi_fc_dt = 2.0 * math.pi * cutoff * dt
        return two_pi_fc_dt / (1.0 + two_pi_fc_dt)

    def reset(self) -> None:
        """Clear filter state (e.g. after occlusion or target re-acquisition)."""
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    def filter(
        self,
        xyz_mm: Sequence[float] | NDArray[np.floating[Any]],
        timestamp_s: float,
    ) -> tuple[float, float, float]:
        """Filter a 3D point in millimeters at ``timestamp_s`` (seconds)."""
        x = np.asarray(xyz_mm, dtype=np.float64).reshape(3)
        t = float(timestamp_s)

        if self._x_prev is None or self._dx_prev is None or self._t_prev is None:
            self._x_prev = x.copy()
            self._dx_prev = np.zeros(3, dtype=np.float64)
            self._t_prev = t
            return (float(x[0]), float(x[1]), float(x[2]))

        dt = t - self._t_prev
        if dt < 0.0:
            # Non-monotonic clock jump: reset cleanly.
            self._x_prev = x.copy()
            self._dx_prev = np.zeros(3, dtype=np.float64)
            self._t_prev = t
            return (float(x[0]), float(x[1]), float(x[2]))
        if dt <= 1e-9:
            return (float(self._x_prev[0]), float(self._x_prev[1]), float(self._x_prev[2]))

        dx = (x - self._x_prev) / dt
        a_d = float(self._alpha(dt, self.d_cutoff))
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(dt, cutoff)
        x_hat = a * x + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t
        return (float(x_hat[0]), float(x_hat[1]), float(x_hat[2]))

    def filter_ns(
        self,
        xyz_mm: Sequence[float] | NDArray[np.floating[Any]],
        timestamp_ns: int,
    ) -> tuple[float, float, float]:
        """Filter a 3D point in millimeters using a nanosecond timestamp."""
        return self.filter(xyz_mm, float(timestamp_ns) * 1e-9)

    def __call__(
        self,
        xyz_mm: Sequence[float] | NDArray[np.floating[Any]],
        timestamp_s: float,
    ) -> tuple[float, float, float]:
        return self.filter(xyz_mm, timestamp_s)


# ---------------------------------------------------------------------------
# 2. Metric RGB <-> Depth Stereo Coordinate Mapping Helpers
# ---------------------------------------------------------------------------


def sample_median_depth_mm(
    depth_mm: NDArray[np.float32],
    u: float,
    v: float,
    window_size: int = 5,
    min_mm: float = 100.0,
    max_mm: float = 8000.0,
) -> float | None:
    """Return robust median of valid finite depth values in a ``window_size x window_size`` patch."""
    h, w = depth_mm.shape[:2]
    if not (math.isfinite(u) and math.isfinite(v)):
        return None
    ui = int(round(u))
    vi = int(round(v))
    r = max(0, window_size // 2)
    x0 = max(0, ui - r)
    x1 = min(w, ui + r + 1)
    y0 = max(0, vi - r)
    y1 = min(h, vi + r + 1)
    if x0 >= x1 or y0 >= y1:
        return None
    patch = depth_mm[y0:y1, x0:x1]
    valid = patch[np.isfinite(patch) & (patch >= min_mm) & (patch <= max_mm)]
    if valid.size == 0:
        return None
    return float(np.median(valid))


def _project_rgb_ray_to_depth_pixel(
    u_rgb: float,
    v_rgb: float,
    z_depth_mm: float,
    rgb_intrinsics: CameraIntrinsics,
    depth_intrinsics: CameraIntrinsics,
    extrinsics: StereoExtrinsics,
) -> tuple[float, float] | None:
    """Invert ``P_rgb = R @ P_depth + t_mm`` along an RGB ray at depth ``z_depth_mm``."""
    d_rgb = np.array(
        [
            (u_rgb - rgb_intrinsics.cx) / rgb_intrinsics.fx,
            (v_rgb - rgb_intrinsics.cy) / rgb_intrinsics.fy,
            1.0,
        ],
        dtype=np.float64,
    )
    rot_t = np.asarray(extrinsics.rotation, dtype=np.float64).T
    t_mm = np.asarray(extrinsics.translation_mm, dtype=np.float64).reshape(3)

    # P_depth(lam) = lam * (R^T d_rgb) - R^T t_mm; solve P_depth[2] == z_depth_mm.
    a = rot_t @ d_rgb
    b = -(rot_t @ t_mm)
    if abs(a[2]) < 1e-9:
        return None
    lam = (z_depth_mm - b[2]) / a[2]
    if lam <= 1.0:
        return None
    p_depth = lam * a + b
    if p_depth[2] <= 1.0:
        return None

    u_d = depth_intrinsics.fx * (p_depth[0] / p_depth[2]) + depth_intrinsics.cx
    v_d = depth_intrinsics.fy * (p_depth[1] / p_depth[2]) + depth_intrinsics.cy
    return (float(u_d), float(v_d))


def map_rgb_pixel_to_depth_3d(
    u_rgb: float,
    v_rgb: float,
    depth: DepthFrame,
    rgb_intrinsics: CameraIntrinsics | None = None,
    extrinsics: StereoExtrinsics | None = None,
) -> tuple[float, float, float, float, float, bool]:
    """Lift an RGB pixel ``(u_rgb, v_rgb)`` to metric 3D coordinates in the depth camera frame.

    Uses 2-step iterative stereo parallax refinement:
    1. Start at scaled ``(u_d0, v_d0)`` and sample robust ``7x7`` median valid depth ``z0``
       (falling back to nominal epipolar priors if ``(u_d0, v_d0)`` falls in an invalid hole).
    2. Back-project ``(u_rgb, v_rgb, z0)`` in RGB camera frame, invert ``P_depth = R^T (P_rgb - t)``,
       re-project onto ``depth.intrinsics`` to obtain ``(u_d1, v_d1)``, and sample ``7x7`` median ``z1``.
    3. Refine once more with ``z1`` to obtain ``(u_d2, v_d2)`` and sample ``5x5`` median ``z_mm``,
       returning exact metric ``(u_d, v_d, x_mm, y_mm, z_mm, depth_valid)``.
    """
    d_intr = depth.intrinsics
    if rgb_intrinsics is None:
        rgb_intrinsics = d_intr
    if extrinsics is None:
        extrinsics = StereoExtrinsics.astra_pro_nominal()

    u_d0 = u_rgb * (d_intr.width / float(rgb_intrinsics.width))
    v_d0 = v_rgb * (d_intr.height / float(rgb_intrinsics.height))

    z0 = sample_median_depth_mm(depth.depth_mm, u_d0, v_d0, window_size=7)
    if z0 is None:
        # Narrow foreground object over an invalid void: probe nominal depths along epipolar ray.
        for z_prior in (650.0, 1000.0, 1600.0, 2400.0):
            cand = _project_rgb_ray_to_depth_pixel(
                u_rgb, v_rgb, z_prior, rgb_intrinsics, d_intr, extrinsics
            )
            if cand is None:
                continue
            z_hit = sample_median_depth_mm(depth.depth_mm, cand[0], cand[1], window_size=7)
            if z_hit is not None:
                z0 = z_hit
                break

    if z0 is None:
        return (float(u_d0), float(v_d0), 0.0, 0.0, 0.0, False)

    # Step 1: initial stereo parallax shift using z0
    uv1 = _project_rgb_ray_to_depth_pixel(u_rgb, v_rgb, z0, rgb_intrinsics, d_intr, extrinsics)
    if uv1 is None:
        return (float(u_d0), float(v_d0), 0.0, 0.0, 0.0, False)
    u_d, v_d = uv1
    z1 = sample_median_depth_mm(depth.depth_mm, u_d, v_d, window_size=7)
    if z1 is None:
        z1 = z0

    # Step 2: refined stereo parallax lock using z1 -> final 5x5 valid median
    uv2 = _project_rgb_ray_to_depth_pixel(u_rgb, v_rgb, z1, rgb_intrinsics, d_intr, extrinsics)
    if uv2 is not None:
        u_d, v_d = uv2
    z_final = sample_median_depth_mm(depth.depth_mm, u_d, v_d, window_size=5)
    if z_final is None:
        z_final = sample_median_depth_mm(depth.depth_mm, u_d, v_d, window_size=7)
    if z_final is None:
        z_final = z1

    # Optional 3rd micro-step if step 2 jumped across a depth discontinuity (>15 mm)
    if abs(z_final - z1) > 15.0:
        uv3 = _project_rgb_ray_to_depth_pixel(
            u_rgb, v_rgb, z_final, rgb_intrinsics, d_intr, extrinsics
        )
        if uv3 is not None:
            z3 = sample_median_depth_mm(depth.depth_mm, uv3[0], uv3[1], window_size=5)
            if z3 is not None:
                u_d, v_d = uv3
                z_final = z3

    x_mm = (u_d - d_intr.cx) * z_final / d_intr.fx
    y_mm = (v_d - d_intr.cy) * z_final / d_intr.fy
    return (float(u_d), float(v_d), float(x_mm), float(y_mm), float(z_final), True)


def _colorize_depth_bgr(depth_mm: NDArray[np.float32], max_mm: float = 3500.0) -> NDArray[np.uint8]:
    """Render a metric depth map as a Turbo-colormapped BGR uint8 image."""
    clipped = np.clip(depth_mm, 0.0, max_mm)
    norm = np.zeros_like(clipped, dtype=np.uint8)
    valid = depth_mm > 0.0
    if np.any(valid):
        norm[valid] = np.clip((clipped[valid] / max_mm) * 255.0, 1, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    bgr[~valid] = (15, 15, 18)
    return bgr


# ---------------------------------------------------------------------------
# 3. BodyGestureTracker3D
# ---------------------------------------------------------------------------


_POSE_LANDMARK_MAP: dict[int, str] = {
    0: "nose",
    2: "left_eye",
    5: "right_eye",
    7: "left_ear",
    8: "right_ear",
    11: "left_shoulder",
    12: "right_shoulder",
    13: "left_elbow",
    14: "right_elbow",
    15: "left_wrist",
    16: "right_wrist",
    23: "left_hip",
    24: "right_hip",
    25: "left_knee",
    26: "right_knee",
    27: "left_ankle",
    28: "right_ankle",
}

SKELETON_EDGES: tuple[tuple[str, str], ...] = (
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
    ("nose", "left_shoulder"),
    ("nose", "right_shoulder"),
)


def compute_joint_angle_3d(a: Joint3D, vertex: Joint3D, c: Joint3D) -> float:
    """Compute true 3D interior angle ``∠(a - vertex - c)`` in degrees ``[0, 180]``."""
    v1 = np.array(
        [a.x_mm - vertex.x_mm, a.y_mm - vertex.y_mm, a.z_mm - vertex.z_mm],
        dtype=np.float64,
    )
    v2 = np.array(
        [c.x_mm - vertex.x_mm, c.y_mm - vertex.y_mm, c.z_mm - vertex.z_mm],
        dtype=np.float64,
    )
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return float("nan")
    cos_val = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(math.degrees(math.acos(cos_val)))


def analyze_pose_geometry(
    joints: dict[str, Joint3D],
    timestamp_ns: int,
    *,
    min_visibility: float = 0.35,
) -> BodyPose3D:
    """Compute torso depth, 3D ergonomic joint angles, and spatial 3D gestures from joints."""

    def _usable(name: str) -> Joint3D | None:
        j = joints.get(name)
        if j is None or not j.depth_valid or j.visibility < min_visibility:
            return None
        return j

    torso_zs = [
        j.z_mm
        for name in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
        if (j := _usable(name)) is not None
    ]
    torso_distance_mm = float(np.median(torso_zs)) if torso_zs else None

    angle_triplets: dict[str, tuple[str, str, str]] = {
        "left_elbow_deg": ("left_shoulder", "left_elbow", "left_wrist"),
        "right_elbow_deg": ("right_shoulder", "right_elbow", "right_wrist"),
        "left_shoulder_deg": ("left_hip", "left_shoulder", "left_elbow"),
        "right_shoulder_deg": ("right_hip", "right_shoulder", "right_elbow"),
    }
    joint_angles_deg: dict[str, float] = {}
    for angle_name, (a_name, v_name, c_name) in angle_triplets.items():
        ja, jv, jc = _usable(a_name), _usable(v_name), _usable(c_name)
        if ja is not None and jv is not None and jc is not None:
            deg = compute_joint_angle_3d(ja, jv, jc)
            if math.isfinite(deg):
                joint_angles_deg[angle_name] = deg

    active_gestures: list[str] = []
    nose = _usable("nose")
    l_sh, r_sh = _usable("left_shoulder"), _usable("right_shoulder")
    l_wr, r_wr = _usable("left_wrist"), _usable("right_wrist")

    # Camera coordinate convention: Y points DOWN, so smaller y_mm is physically HIGHER.
    left_raised = False
    if l_wr is not None:
        if (l_sh is not None and l_wr.y_mm < l_sh.y_mm - 80.0) or (
            nose is not None and l_wr.y_mm < nose.y_mm + 30.0
        ):
            left_raised = True
            active_gestures.append("HAND_RAISED_LEFT")

    right_raised = False
    if r_wr is not None:
        if (r_sh is not None and r_wr.y_mm < r_sh.y_mm - 80.0) or (
            nose is not None and r_wr.y_mm < nose.y_mm + 30.0
        ):
            right_raised = True
            active_gestures.append("HAND_RAISED_RIGHT")

    if left_raised and right_raised:
        active_gestures.append("BOTH_HANDS_UP")

    if torso_distance_mm is not None:
        if l_wr is not None and (torso_distance_mm - l_wr.z_mm) >= 250.0:
            active_gestures.append("VIRTUAL_TOUCH_LEFT")
        if r_wr is not None and (torso_distance_mm - r_wr.z_mm) >= 250.0:
            active_gestures.append("VIRTUAL_TOUCH_RIGHT")
        if torso_distance_mm < 700.0:
            active_gestures.append("CLOSE_PROXIMITY_ALERT")

    return BodyPose3D(
        joints=joints,
        torso_distance_mm=torso_distance_mm,
        joint_angles_deg=joint_angles_deg,
        active_gestures=active_gestures,
        timestamp_ns=timestamp_ns,
    )


class BodyGestureTracker3D:
    """Metric 3D human pose, ergonomic angle, and spatial gesture tracker."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        smooth: bool = True,
        *,
        allow_download: bool = True,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self.smooth = bool(smooth)
        self._filters: dict[str, OneEuroFilter3D] = {}
        self._landmarker: Any = None
        self.model_path: Path | None = None
        self.backend_name: str = "depth_fallback"

        asset = ensure_model_asset(
            POSE_LANDMARKER_SPEC,
            model_dir=model_dir,
            allow_download=allow_download,
        )
        if asset is not None:
            try:
                from mediapipe.tasks.python import BaseOptions, vision

                opts = vision.PoseLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(asset)),
                    running_mode=vision.RunningMode.IMAGE,
                    num_poses=1,
                    min_pose_detection_confidence=min_detection_confidence,
                    min_pose_presence_confidence=min_presence_confidence,
                    min_tracking_confidence=min_tracking_confidence,
                )
                self._landmarker = vision.PoseLandmarker.create_from_options(opts)
                self.model_path = asset
                self.backend_name = "mediapipe_tasks"
            except Exception as exc:  # pragma: no cover - runtime guard
                logger.warning("PoseLandmarker init failed (%s); using depth fallback.", exc)
                self._landmarker = None

    def reset_filters(self) -> None:
        """Reset all per-joint 1-Euro temporal smoothers."""
        self._filters.clear()

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            finally:
                self._landmarker = None

    def __enter__(self) -> BodyGestureTracker3D:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _smooth_joint(self, name: str, x_mm: float, y_mm: float, z_mm: float, ts_ns: int) -> tuple[float, float, float]:
        if not self.smooth:
            return (x_mm, y_mm, z_mm)
        flt = self._filters.get(name)
        if flt is None:
            flt = OneEuroFilter3D(min_cutoff=1.2, beta=0.015, d_cutoff=1.0)
            self._filters[name] = flt
        return flt.filter_ns((x_mm, y_mm, z_mm), ts_ns)

    def _fallback_depth_joints(self, depth: DepthFrame, ts_ns: int) -> dict[str, Joint3D]:
        """Lightweight foreground contour fallback when RGB or MediaPipe model is unavailable."""
        mask = ((depth.depth_mm >= 350.0) & (depth.depth_mm <= 3200.0)).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return {}
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < 2500.0:
            return {}
        x, y, w, h = cv2.boundingRect(largest)
        intr = depth.intrinsics

        def _make(name: str, u: float, v: float) -> Joint3D | None:
            z = sample_median_depth_mm(depth.depth_mm, u, v, window_size=7)
            if z is None:
                return None
            xm = (u - intr.cx) * z / intr.fx
            ym = (v - intr.cy) * z / intr.fy
            xm, ym, zm = self._smooth_joint(name, xm, ym, z, ts_ns)
            return Joint3D(
                name=name,
                u_px=float(u),
                v_px=float(v),
                x_mm=xm,
                y_mm=ym,
                z_mm=zm,
                visibility=0.6,
                depth_valid=True,
            )

        candidates = {
            "nose": (x + 0.50 * w, y + 0.16 * h),
            "left_shoulder": (x + 0.68 * w, y + 0.34 * h),
            "right_shoulder": (x + 0.32 * w, y + 0.34 * h),
            "left_hip": (x + 0.62 * w, y + 0.72 * h),
            "right_hip": (x + 0.38 * w, y + 0.72 * h),
        }
        joints: dict[str, Joint3D] = {}
        for jname, (u, v) in candidates.items():
            jt = _make(jname, u, v)
            if jt is not None:
                joints[jname] = jt
        return joints

    def process(
        self,
        bundle: SyncedFrameBundle,
        extrinsics: StereoExtrinsics | None = None,
    ) -> BodyPose3D:
        """Detect 2D skeleton and lift landmarks into metric 3D camera coordinates."""
        ts_ns = bundle.rgb.timestamp_ns if bundle.rgb is not None else bundle.depth.timestamp_ns
        if extrinsics is None:
            extrinsics = StereoExtrinsics.astra_pro_nominal()

        joints: dict[str, Joint3D] = {}
        if self._landmarker is not None and bundle.rgb is not None:
            import mediapipe as mp

            rgb_img = np.ascontiguousarray(cv2.cvtColor(bundle.rgb.bgr, cv2.COLOR_BGR2RGB))
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)
            result = self._landmarker.detect(mp_img)
            if result.pose_landmarks:
                landmarks = result.pose_landmarks[0]
                h_rgb, w_rgb = bundle.rgb.bgr.shape[:2]
                rgb_intr = (
                    bundle.rgb.intrinsics
                    if (bundle.rgb.intrinsics.width == w_rgb and bundle.rgb.intrinsics.height == h_rgb)
                    else bundle.rgb.intrinsics.scaled(w_rgb, h_rgb)
                )
                for idx, name in _POSE_LANDMARK_MAP.items():
                    if idx >= len(landmarks):
                        continue
                    lm = landmarks[idx]
                    u_rgb = float(lm.x * w_rgb)
                    v_rgb = float(lm.y * h_rgb)
                    vis = float(getattr(lm, "visibility", 1.0) or 0.0)
                    _, _, x_mm, y_mm, z_mm, depth_ok = map_rgb_pixel_to_depth_3d(
                        u_rgb,
                        v_rgb,
                        bundle.depth,
                        rgb_intrinsics=rgb_intr,
                        extrinsics=extrinsics,
                    )
                    if depth_ok:
                        x_mm, y_mm, z_mm = self._smooth_joint(name, x_mm, y_mm, z_mm, ts_ns)
                    elif name in self._filters:
                        self._filters[name].reset()

                    joints[name] = Joint3D(
                        name=name,
                        u_px=u_rgb,
                        v_px=v_rgb,
                        x_mm=x_mm,
                        y_mm=y_mm,
                        z_mm=z_mm,
                        visibility=vis,
                        depth_valid=depth_ok,
                    )
        elif bundle.rgb is None or self._landmarker is None:
            joints = self._fallback_depth_joints(bundle.depth, ts_ns)

        return analyze_pose_geometry(joints, ts_ns)

    def annotate(self, bundle: SyncedFrameBundle, pose: BodyPose3D) -> NDArray[np.uint8]:
        """Render 2D skeleton, metric 3D tags, joint angles, and gesture badges onto BGR copy."""
        canvas = (
            bundle.rgb.bgr.copy()
            if bundle.rgb is not None
            else _colorize_depth_bgr(bundle.depth.depth_mm)
        )
        h, w = canvas.shape[:2]

        # Skeleton edges
        for a_name, b_name in SKELETON_EDGES:
            ja = pose.joints.get(a_name)
            jb = pose.joints.get(b_name)
            if ja is None or jb is None:
                continue
            if ja.visibility < 0.3 or jb.visibility < 0.3:
                continue
            pt1 = (int(round(ja.u_px)), int(round(ja.v_px)))
            pt2 = (int(round(jb.u_px)), int(round(jb.v_px)))
            color = (60, 230, 120) if (ja.depth_valid and jb.depth_valid) else (130, 140, 160)
            cv2.line(canvas, pt1, pt2, color, 2, cv2.LINE_AA)

        # Joints & metric 3D coordinates for key landmarks
        tag_joints = {"nose", "left_wrist", "right_wrist", "left_shoulder", "right_shoulder"}
        for name, jt in pose.joints.items():
            if jt.visibility < 0.3:
                continue
            pt = (int(round(jt.u_px)), int(round(jt.v_px)))
            color = (0, 255, 140) if jt.depth_valid else (0, 140, 255)
            cv2.circle(canvas, pt, 5, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, pt, 6, (20, 20, 20), 1, cv2.LINE_AA)
            if name in tag_joints and jt.depth_valid:
                label = f"{name}:({jt.x_mm:.0f},{jt.y_mm:.0f},{jt.z_mm:.0f})mm"
                tx = max(4, min(w - 220, pt[0] + 8))
                ty = max(18, min(h - 8, pt[1] - 6))
                cv2.putText(
                    canvas,
                    label,
                    (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (245, 250, 255),
                    1,
                    cv2.LINE_AA,
                )

        # Joint angle labels near elbows/shoulders
        angle_anchors = {
            "left_elbow_deg": "left_elbow",
            "right_elbow_deg": "right_elbow",
            "left_shoulder_deg": "left_shoulder",
            "right_shoulder_deg": "right_shoulder",
        }
        for ang_key, anchor in angle_anchors.items():
            if ang_key in pose.joint_angles_deg and anchor in pose.joints:
                jt = pose.joints[anchor]
                cv2.putText(
                    canvas,
                    f"{pose.joint_angles_deg[ang_key]:.0f} deg",
                    (int(round(jt.u_px)) + 6, int(round(jt.v_px)) + 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (80, 235, 255),
                    1,
                    cv2.LINE_AA,
                )

        # Top HUD bar
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (w, 54), (18, 22, 28), -1)
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0.0, canvas)
        torso_str = f"{pose.torso_distance_mm:.0f} mm" if pose.torso_distance_mm is not None else "N/A"
        cv2.putText(
            canvas,
            f"3D POSE | Torso: {torso_str} | Joints: {len(pose.joints)}",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (235, 245, 255),
            1,
            cv2.LINE_AA,
        )
        gest_text = ", ".join(pose.active_gestures) if pose.active_gestures else "NONE"
        gest_color = (0, 230, 255) if pose.active_gestures else (160, 175, 190)
        cv2.putText(
            canvas,
            f"Gestures: {gest_text}",
            (10, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            gest_color,
            1,
            cv2.LINE_AA,
        )
        return canvas


# ---------------------------------------------------------------------------
# 4. FaceLivenessEngine3D — 5-Cue 3D Structured-Light Anti-Spoofing Gate
# ---------------------------------------------------------------------------


# MediaPipe 468/478 FaceMesh landmark index groups
_MP_NOSE_IDXS = (1, 4, 5, 195)
_MP_LEFT_CHEEK_IDXS = (50, 101, 118, 123)
_MP_RIGHT_CHEEK_IDXS = (280, 330, 347, 352)


@dataclass
class _DetectedFace2D:
    bbox_xywh: tuple[int, int, int, int]
    nose_center_uv: tuple[float, float]
    left_cheek_uv: tuple[float, float]
    right_cheek_uv: tuple[float, float]
    from_landmarks: bool


class FaceLivenessEngine3D:
    """Bank-grade 5-cue 3D structured-light face anti-spoofing gate.

    Cues:
      1. Range (``350..2200 mm``) & valid depth coverage inside 75% core face ellipse (``>= 0.55``).
      2. Pose-invariant SVD 3D plane-fit normal RMS residual (``4.0..35.0 mm``) defeating
         flat photos and 35°-tilted tablets/phones.
      3. Pose-invariant 3D nose-to-cheek protrusion relief along oriented plane normal
         (``8.0..50.0 mm``) defeating flat prints and concave hollow masks.
      4. Bi-axial 2D quadratic surface convexity gate (both eigenvalues of ``[[a, c/2], [c/2, b]]``
         strictly ``< -1.5e-4`` 1/mm) defeating horizontally bent paper cylinder spoofs.
      5. Optional 850nm IR reflectance gate (rejecting dead-black ``p90 < 15`` and clipped
         specular glare ``> 60%`` saturation).
    """

    # Biometric gate thresholds
    MIN_RANGE_MM: float = 350.0
    MAX_RANGE_MM: float = 2200.0
    MIN_VALID_COVERAGE: float = 0.55
    MIN_PLANE_RESIDUAL_MM: float = 4.0
    MAX_PLANE_RESIDUAL_MM: float = 35.0
    MIN_NOSE_RELIEF_MM: float = 8.0
    MAX_NOSE_RELIEF_MM: float = 50.0
    MAX_CONVEX_EIGVAL_INV_MM: float = -1.5e-4
    BACKGROUND_BAND_MM: float = 120.0

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        allow_download: bool = True,
        min_detection_confidence: float = 0.5,
    ) -> None:
        self._face_landmarker: Any = None
        self._haar_cascade: cv2.CascadeClassifier | None = None
        self.model_path: Path | None = None
        self.backend_name: str = "opencv_haar"

        asset = ensure_model_asset(
            FACE_LANDMARKER_SPEC,
            model_dir=model_dir,
            allow_download=allow_download,
        )
        if asset is not None:
            try:
                from mediapipe.tasks.python import BaseOptions, vision

                opts = vision.FaceLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(asset)),
                    running_mode=vision.RunningMode.IMAGE,
                    num_faces=1,
                    min_face_detection_confidence=min_detection_confidence,
                    min_face_presence_confidence=min_detection_confidence,
                    min_tracking_confidence=min_detection_confidence,
                )
                self._face_landmarker = vision.FaceLandmarker.create_from_options(opts)
                self.model_path = asset
                self.backend_name = "mediapipe_tasks"
            except Exception as exc:  # pragma: no cover - runtime guard
                logger.warning("FaceLandmarker init failed (%s); using Haar fallback.", exc)
                self._face_landmarker = None

        haar_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if haar_path.is_file():
            clf = cv2.CascadeClassifier(str(haar_path))
            if not clf.empty():
                self._haar_cascade = clf

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if self._face_landmarker is not None:
            try:
                self._face_landmarker.close()
            finally:
                self._face_landmarker = None

    def __enter__(self) -> FaceLivenessEngine3D:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @staticmethod
    def _face_from_bbox(bbox_xywh: tuple[int, int, int, int]) -> _DetectedFace2D:
        x, y, w, h = bbox_xywh
        return _DetectedFace2D(
            bbox_xywh=(int(x), int(y), int(w), int(h)),
            nose_center_uv=(x + 0.50 * w, y + 0.52 * h),
            left_cheek_uv=(x + 0.25 * w, y + 0.55 * h),
            right_cheek_uv=(x + 0.75 * w, y + 0.55 * h),
            from_landmarks=False,
        )

    def _detect_face_2d(self, bgr: NDArray[np.uint8]) -> _DetectedFace2D | None:
        h, w = bgr.shape[:2]
        if self._face_landmarker is not None:
            import mediapipe as mp

            rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = self._face_landmarker.detect(mp_img)
            if res.face_landmarks:
                lms = res.face_landmarks[0]
                xs = np.array([lm.x * w for lm in lms], dtype=np.float64)
                ys = np.array([lm.y * h for lm in lms], dtype=np.float64)
                x0 = int(max(0, math.floor(float(xs.min()))))
                y0 = int(max(0, math.floor(float(ys.min()))))
                x1 = int(min(w, math.ceil(float(xs.max()))))
                y1 = int(min(h, math.ceil(float(ys.max()))))
                bw, bh = x1 - x0, y1 - y0
                if bw >= 20 and bh >= 20:
                    def _mean_uv(idxs: tuple[int, ...]) -> tuple[float, float]:
                        valid_i = [i for i in idxs if i < len(lms)]
                        return (
                            float(np.mean([lms[i].x * w for i in valid_i])),
                            float(np.mean([lms[i].y * h for i in valid_i])),
                        )

                    return _DetectedFace2D(
                        bbox_xywh=(x0, y0, bw, bh),
                        nose_center_uv=_mean_uv(_MP_NOSE_IDXS),
                        left_cheek_uv=_mean_uv(_MP_LEFT_CHEEK_IDXS),
                        right_cheek_uv=_mean_uv(_MP_RIGHT_CHEEK_IDXS),
                        from_landmarks=True,
                    )

        if self._haar_cascade is not None:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            dets = self._haar_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40)
            )
            if len(dets) > 0:
                best = max(dets, key=lambda d: int(d[2]) * int(d[3]))
                return self._face_from_bbox((int(best[0]), int(best[1]), int(best[2]), int(best[3])))
        return None

    @staticmethod
    def _evaluate_ir_cue(
        ir: IRFrame,
        u_d: NDArray[np.float64],
        v_d: NDArray[np.float64],
        in_ellipse_mask: NDArray[np.bool_],
        bbox_fallback: tuple[int, int, int, int],
        depth_hw: tuple[int, int] | None = None,
        ref_hw: tuple[int, int] | None = None,
    ) -> tuple[bool, list[str]]:
        """Evaluate 850nm IR face reflectance for dead-black or clipped specular glare spoofs."""
        ir_img = (
            align_ir_to_depth_grid(ir.ir_u16, depth_hw)
            if depth_hw is not None
            else ir.ir_u16
        )
        h_ir, w_ir = ir_img.shape[:2]

        if np.any(in_ellipse_mask):
            ui = np.clip(np.rint(u_d[in_ellipse_mask]).astype(np.int32), 0, w_ir - 1)
            vi = np.clip(np.rint(v_d[in_ellipse_mask]).astype(np.int32), 0, h_ir - 1)
            samples = ir_img[vi, ui]
        else:
            x, y, bw, bh = bbox_fallback
            if ref_hw is not None and ref_hw[0] > 0 and ref_hw[1] > 0:
                sx = w_ir / float(ref_hw[1])
                sy = h_ir / float(ref_hw[0])
                x0 = max(0, int(math.floor(x * sx)))
                y0 = max(0, int(math.floor(y * sy)))
                x1 = min(w_ir, int(math.ceil((x + bw) * sx)))
                y1 = min(h_ir, int(math.ceil((y + bh) * sy)))
            else:
                x0, y0 = max(0, x), max(0, y)
                x1, y1 = min(w_ir, x + bw), min(h_ir, y + bh)
            samples = ir_img[y0:y1, x0:x1].ravel()

        if samples.size == 0:
            return (False, ["IR_DEAD_BLACK_SPOOF"])

        reasons: list[str] = []
        p90 = float(np.percentile(samples, 90))
        if p90 < 15.0:
            reasons.append("IR_DEAD_BLACK_SPOOF")

        # Bit-depth-aware saturation threshold (8-bit, 10-bit Astra Pro, 12-bit, or 16-bit)
        frame_max = int(ir_img.max()) if ir_img.size > 0 else 0
        if frame_max <= 255:
            sat_thresh = 254
        elif frame_max <= 1023:
            sat_thresh = 1020
        elif frame_max <= 4095:
            sat_thresh = 4090
        else:
            sat_thresh = 65500

        sat_ratio = float(np.mean(samples >= sat_thresh))
        if sat_ratio > 0.60:
            reasons.append("IR_SPECULAR_GLARE_SPOOF")

        return (len(reasons) == 0, reasons)

    def evaluate(
        self,
        bundle: SyncedFrameBundle,
        extrinsics: StereoExtrinsics | None = None,
        face_bbox_override: tuple[int, int, int, int] | None = None,
    ) -> LivenessVerdict:
        """Run the 5-cue 3D structured-light anti-spoofing pipeline on a synced frame bundle."""
        depth = bundle.depth
        h_d, w_d = depth.depth_mm.shape[:2]
        d_intr = (
            depth.intrinsics
            if (depth.intrinsics.width == w_d and depth.intrinsics.height == h_d)
            else depth.intrinsics.scaled(w_d, h_d)
        )

        if bundle.rgb is not None:
            h_rgb, w_rgb = bundle.rgb.bgr.shape[:2]
            ref_intr = (
                bundle.rgb.intrinsics
                if (bundle.rgb.intrinsics.width == w_rgb and bundle.rgb.intrinsics.height == h_rgb)
                else bundle.rgb.intrinsics.scaled(w_rgb, h_rgb)
            )
            ext = extrinsics if extrinsics is not None else StereoExtrinsics.astra_pro_nominal()
        else:
            ref_intr = d_intr
            ext = (
                extrinsics
                if extrinsics is not None
                else StereoExtrinsics(
                    rotation=np.eye(3, dtype=np.float64),
                    translation_mm=np.zeros(3, dtype=np.float64),
                )
            )

        face: _DetectedFace2D | None = None
        if face_bbox_override is not None:
            face = self._face_from_bbox(face_bbox_override)
        elif bundle.rgb is not None:
            face = self._detect_face_2d(bundle.rgb.bgr)

        if face is None:
            return LivenessVerdict(
                is_live_3d_face=False,
                face_detected=False,
                confidence=0.0,
                reject_reasons=["NO_FACE_DETECTED"],
                face_bbox_xywh=None,
                nose_tip_depth_mm=None,
                nose_to_cheek_relief_mm=None,
                plane_fit_rms_residual_mm=None,
                valid_depth_coverage=0.0,
                ir_skin_reflectance_ok=None,
            )

        bx, by, bw, bh = face.bbox_xywh
        if bw < 10 or bh < 10:
            return LivenessVerdict(
                is_live_3d_face=False,
                face_detected=False,
                confidence=0.0,
                reject_reasons=["FACE_TOO_SMALL"],
                face_bbox_xywh=face.bbox_xywh,
                nose_tip_depth_mm=None,
                nose_to_cheek_relief_mm=None,
                plane_fit_rms_residual_mm=None,
                valid_depth_coverage=0.0,
                ir_skin_reflectance_ok=None,
            )

        # Back-project valid depth pixels within a generous parallax-padded candidate crop and
        # project into reference (RGB) image plane (exact forward projection, zero interpolation bias).
        depth_arr = depth.depth_mm
        t_norm = float(np.linalg.norm(ext.translation_mm))
        pad_x = int(math.ceil(d_intr.fx * max(t_norm, 40.0) / self.MIN_RANGE_MM)) + 32
        pad_y = int(math.ceil(d_intr.fy * max(t_norm, 40.0) / self.MIN_RANGE_MM)) + 32
        sx = d_intr.width / float(ref_intr.width)
        sy = d_intr.height / float(ref_intr.height)
        rx0 = max(0, int(math.floor(bx * sx)) - pad_x)
        ry0 = max(0, int(math.floor(by * sy)) - pad_y)
        rx1 = min(w_d, int(math.ceil((bx + bw) * sx)) + pad_x)
        ry1 = min(h_d, int(math.ceil((by + bh) * sy)) + pad_y)

        sub_depth = depth_arr[ry0:ry1, rx0:rx1]
        valid_mask = np.isfinite(sub_depth) & (sub_depth > 0.0)
        vs_sub, us_sub = np.nonzero(valid_mask)
        us = us_sub + rx0
        vs = vs_sub + ry0
        if us.size == 0:
            ir_ok, ir_reasons = (None, [])
            if bundle.ir is not None:
                ir_ok, ir_reasons = self._evaluate_ir_cue(
                    bundle.ir,
                    np.empty(0),
                    np.empty(0),
                    np.empty(0, dtype=bool),
                    face.bbox_xywh,
                    depth_hw=(h_d, w_d),
                    ref_hw=(ref_intr.height, ref_intr.width),
                )
            return LivenessVerdict(
                is_live_3d_face=False,
                face_detected=True,
                confidence=0.0,
                reject_reasons=["LOW_DEPTH_COVERAGE", *ir_reasons],
                face_bbox_xywh=face.bbox_xywh,
                nose_tip_depth_mm=None,
                nose_to_cheek_relief_mm=None,
                plane_fit_rms_residual_mm=None,
                valid_depth_coverage=0.0,
                ir_skin_reflectance_ok=ir_ok,
            )

        z_all = depth_arr[vs, us].astype(np.float64)
        x_all = (us.astype(np.float64) - d_intr.cx) * z_all / d_intr.fx
        y_all = (vs.astype(np.float64) - d_intr.cy) * z_all / d_intr.fy
        pts_depth = np.column_stack((x_all, y_all, z_all))

        rot = np.asarray(ext.rotation, dtype=np.float64)
        t_mm = np.asarray(ext.translation_mm, dtype=np.float64).reshape(3)
        pts_rgb = pts_depth @ rot.T + t_mm

        in_front = pts_rgb[:, 2] > 1.0
        pts_depth = pts_depth[in_front]
        pts_rgb = pts_rgb[in_front]
        us_f = us[in_front].astype(np.float64)
        vs_f = vs[in_front].astype(np.float64)

        u_proj = ref_intr.fx * (pts_rgb[:, 0] / pts_rgb[:, 2]) + ref_intr.cx
        v_proj = ref_intr.fy * (pts_rgb[:, 1] / pts_rgb[:, 2]) + ref_intr.cy

        # Core 75% central face ellipse in reference image space
        cx_face = bx + 0.5 * bw
        cy_face = by + 0.5 * bh
        rx_core = 0.75 * 0.5 * bw
        ry_core = 0.75 * 0.5 * bh
        ellipse_norm = ((u_proj - cx_face) / rx_core) ** 2 + ((v_proj - cy_face) / ry_core) ** 2
        in_core_ellipse = ellipse_norm <= 1.0

        # Expected depth-pixel count covering the 75% core ellipse
        area_scale = (d_intr.fx * d_intr.fy) / (ref_intr.fx * ref_intr.fy)
        expected_core_px = max(1.0, math.pi * rx_core * ry_core * area_scale)

        if not np.any(in_core_ellipse):
            ir_ok, ir_reasons = (None, [])
            if bundle.ir is not None:
                ir_ok, ir_reasons = self._evaluate_ir_cue(
                    bundle.ir,
                    us_f,
                    vs_f,
                    in_core_ellipse,
                    face.bbox_xywh,
                    depth_hw=(h_d, w_d),
                    ref_hw=(ref_intr.height, ref_intr.width),
                )
            return LivenessVerdict(
                is_live_3d_face=False,
                face_detected=True,
                confidence=0.0,
                reject_reasons=["LOW_DEPTH_COVERAGE", *ir_reasons],
                face_bbox_xywh=face.bbox_xywh,
                nose_tip_depth_mm=None,
                nose_to_cheek_relief_mm=None,
                plane_fit_rms_residual_mm=None,
                valid_depth_coverage=0.0,
                ir_skin_reflectance_ok=ir_ok,
            )

        # Robust foreground face median Z (use inner 50% ellipse first to avoid background ears/wall)
        inner50 = ellipse_norm <= (0.50 / 0.75) ** 2
        seed_z = pts_depth[inner50, 2] if np.count_nonzero(inner50) >= 20 else pts_depth[in_core_ellipse, 2]
        median_face_z = float(np.median(seed_z))

        # Trim background/foreground outliers outside +-120 mm band around median_face_z
        in_depth_band = np.abs(pts_depth[:, 2] - median_face_z) <= self.BACKGROUND_BAND_MM
        core_face_mask = in_core_ellipse & in_depth_band
        core_count = int(np.count_nonzero(core_face_mask))
        valid_depth_coverage = float(min(1.0, core_count / expected_core_px))

        # Recompute clean median Z on trimmed core face points
        if core_count > 0:
            median_face_z = float(np.median(pts_depth[core_face_mask, 2]))

        reject_reasons: list[str] = []

        # --- Cue 1: Range & Valid Depth Coverage ---
        if not (self.MIN_RANGE_MM <= median_face_z <= self.MAX_RANGE_MM):
            reject_reasons.append("OUT_OF_RANGE")
        if valid_depth_coverage < self.MIN_VALID_COVERAGE:
            reject_reasons.append("LOW_DEPTH_COVERAGE")

        # --- Cue 5: Optional 850nm IR Reflectance ---
        ir_skin_ok: bool | None = None
        if bundle.ir is not None:
            ir_skin_ok, ir_reasons = self._evaluate_ir_cue(
                bundle.ir,
                us_f,
                vs_f,
                core_face_mask,
                face.bbox_xywh,
                depth_hw=(h_d, w_d),
                ref_hw=(ref_intr.height, ref_intr.width),
            )
            reject_reasons.extend(ir_reasons)

        if core_count < 30:
            if "LOW_DEPTH_COVERAGE" not in reject_reasons:
                reject_reasons.append("LOW_DEPTH_COVERAGE")
            return LivenessVerdict(
                is_live_3d_face=False,
                face_detected=True,
                confidence=0.0,
                reject_reasons=reject_reasons,
                face_bbox_xywh=face.bbox_xywh,
                nose_tip_depth_mm=None,
                nose_to_cheek_relief_mm=None,
                plane_fit_rms_residual_mm=None,
                valid_depth_coverage=valid_depth_coverage,
                ir_skin_reflectance_ok=ir_skin_ok,
            )

        # --- Cue 2: Pose-Invariant SVD 3D Plane-Fit Normal Residual ---
        # Using symmetric eigendecomposition of P0^T P0 yields exact SVD right singular vectors Vt
        # across 100% of core points without allocating the (N, 3) U matrix (~10x faster).
        p_core = pts_depth[core_face_mask]
        p_mean = np.mean(p_core, axis=0)
        p0 = p_core - p_mean
        _, eigvecs = np.linalg.eigh(p0.T @ p0)
        vt = eigvecs[:, ::-1].T  # rows ordered by descending singular value: [u1, u2, normal]
        normal = vt[2].copy()
        # Orient normal strictly toward the camera (camera looks along +Z, so toward-cam has n_z < 0).
        if normal[2] > 0.0:
            normal = -normal

        residuals = p0 @ normal
        plane_fit_rms_residual_mm = float(np.sqrt(np.mean(residuals ** 2)))

        if plane_fit_rms_residual_mm < self.MIN_PLANE_RESIDUAL_MM:
            reject_reasons.append("FLAT_SURFACE_SPOOF")
        elif plane_fit_rms_residual_mm > self.MAX_PLANE_RESIDUAL_MM:
            reject_reasons.append("EXCESSIVE_DEPTH_NOISE")

        # --- Cue 3: Pose-Invariant 3D Nose-to-Cheek Protrusion Relief ---
        # Evaluate nose & cheek ROIs across trimmed face points (allowing full face bbox within depth band)
        in_bbox = (
            (u_proj >= bx)
            & (u_proj <= bx + bw)
            & (v_proj >= by)
            & (v_proj <= by + bh)
            & in_depth_band
        )
        u_face = u_proj[in_bbox]
        v_face = v_proj[in_bbox]
        p_face = pts_depth[in_bbox]
        protrusion_all = (p_face - p_mean) @ normal

        nu, nv = face.nose_center_uv
        nrx, nry = max(4.0, 0.09 * bw), max(4.0, 0.10 * bh)
        nose_mask = ((u_face - nu) / nrx) ** 2 + ((v_face - nv) / nry) ** 2 <= 1.0

        lcu, lcv = face.left_cheek_uv
        rcu, rcv = face.right_cheek_uv
        crx, cry = max(4.0, 0.09 * bw), max(4.0, 0.11 * bh)
        l_cheek_mask = ((u_face - lcu) / crx) ** 2 + ((v_face - lcv) / cry) ** 2 <= 1.0
        r_cheek_mask = ((u_face - rcu) / crx) ** 2 + ((v_face - rcv) / cry) ** 2 <= 1.0
        cheek_mask = l_cheek_mask | r_cheek_mask

        nose_tip_depth_mm: float | None = None
        nose_to_cheek_relief_mm: float | None = None

        if np.any(nose_mask):
            nose_tip_depth_mm = float(np.median(p_face[nose_mask, 2]))
        if np.any(nose_mask) and np.any(cheek_mask):
            nose_prot = float(np.median(protrusion_all[nose_mask]))
            # Balance left and right cheeks symmetrically when both are visible
            cheek_prots: list[float] = []
            if np.any(l_cheek_mask):
                cheek_prots.append(float(np.median(protrusion_all[l_cheek_mask])))
            if np.any(r_cheek_mask):
                cheek_prots.append(float(np.median(protrusion_all[r_cheek_mask])))
            cheek_prot = float(np.mean(cheek_prots))
            nose_to_cheek_relief_mm = nose_prot - cheek_prot

        if (
            nose_to_cheek_relief_mm is None
            or nose_to_cheek_relief_mm < self.MIN_NOSE_RELIEF_MM
            or nose_to_cheek_relief_mm > self.MAX_NOSE_RELIEF_MM
        ):
            reject_reasons.append("INSUFFICIENT_NOSE_RELIEF")

        # --- Cue 4: Bi-Axial 3D Convexity Gate (Defeats Bent Paper Cylinder Spoofs) ---
        # Project centered 3D points onto in-plane principal axes (u1, u2) and fit quadratic height:
        # h(x1, x2) = a*x1^2 + b*x2^2 + c*x1*x2 + d*x1 + e*x2 + f
        x1 = p0 @ vt[0]
        x2 = p0 @ vt[1]
        h_cam = residuals  # signed height toward camera

        scale = float(max(np.std(x1), np.std(x2), 1.0))
        x1_s = x1 / scale
        x2_s = x2 / scale
        design = np.column_stack(
            (x1_s ** 2, x2_s ** 2, x1_s * x2_s, x1_s, x2_s, np.ones_like(x1_s))
        )
        gram = design.T @ design
        rhs = design.T @ h_cam
        try:
            coeffs = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            coeffs, _, _, _ = np.linalg.lstsq(design, h_cam, rcond=None)
        inv_s2 = 1.0 / (scale * scale)
        a_coef = float(coeffs[0] * inv_s2)
        b_coef = float(coeffs[1] * inv_s2)
        c_coef = float(coeffs[2] * inv_s2)

        hess_half = np.array([[a_coef, 0.5 * c_coef], [0.5 * c_coef, b_coef]], dtype=np.float64)
        eigvals = np.linalg.eigvalsh(hess_half)
        min_eig = float(eigvals[0])
        max_eig = float(eigvals[1])

        if max_eig >= self.MAX_CONVEX_EIGVAL_INV_MM:
            if min_eig < self.MAX_CONVEX_EIGVAL_INV_MM:
                reject_reasons.append("CYLINDRICAL_BENT_PHOTO_SPOOF")
            elif "FLAT_SURFACE_SPOOF" not in reject_reasons:
                reject_reasons.append("NON_CONVEX_SURFACE_SPOOF")

        is_live = len(reject_reasons) == 0

        # Smooth confidence score in [0.0, 1.0]
        cov_score = float(np.clip((valid_depth_coverage - 0.30) / 0.55, 0.0, 1.0))
        plane_score = float(np.clip((plane_fit_rms_residual_mm - 2.0) / 6.0, 0.0, 1.0))
        relief_val = nose_to_cheek_relief_mm if nose_to_cheek_relief_mm is not None else 0.0
        relief_score = float(np.clip((relief_val - 4.0) / 14.0, 0.0, 1.0))
        convex_score = float(np.clip((-max_eig) / 1.5e-3, 0.0, 1.0))
        ir_score = 1.0 if (ir_skin_ok is None or ir_skin_ok) else 0.0
        raw_conf = 0.20 * cov_score + 0.25 * plane_score + 0.30 * relief_score + 0.20 * convex_score + 0.05 * ir_score
        confidence = float(np.clip(0.65 + 0.35 * raw_conf, 0.65, 0.99)) if is_live else float(
            np.clip(raw_conf * 0.35, 0.0, 0.35)
        )

        return LivenessVerdict(
            is_live_3d_face=is_live,
            face_detected=True,
            confidence=confidence,
            reject_reasons=reject_reasons,
            face_bbox_xywh=face.bbox_xywh,
            nose_tip_depth_mm=nose_tip_depth_mm,
            nose_to_cheek_relief_mm=nose_to_cheek_relief_mm,
            plane_fit_rms_residual_mm=plane_fit_rms_residual_mm,
            valid_depth_coverage=valid_depth_coverage,
            ir_skin_reflectance_ok=ir_skin_ok,
        )

    def annotate(self, bundle: SyncedFrameBundle, verdict: LivenessVerdict) -> NDArray[np.uint8]:
        """Render green LIVE 3D FACE / red SPOOF REJECTED box and biometric telemetry HUD."""
        canvas = (
            bundle.rgb.bgr.copy()
            if bundle.rgb is not None
            else _colorize_depth_bgr(bundle.depth.depth_mm)
        )
        h, w = canvas.shape[:2]

        if not verdict.face_detected:
            banner_color = (40, 180, 220)
            banner_text = "NO FACE DETECTED"
        elif verdict.is_live_3d_face:
            banner_color = (50, 215, 80)
            banner_text = f"LIVE 3D FACE ({verdict.confidence * 100.0:.0f}%)"
        else:
            banner_color = (45, 50, 235)
            banner_text = f"SPOOF REJECTED ({verdict.confidence * 100.0:.0f}%)"

        if verdict.face_bbox_xywh is not None:
            x, y, bw, bh = verdict.face_bbox_xywh
            cv2.rectangle(canvas, (x, y), (x + bw, y + bh), banner_color, 2, cv2.LINE_AA)
            # Draw 75% core measurement ellipse
            cv2.ellipse(
                canvas,
                (int(round(x + 0.5 * bw)), int(round(y + 0.5 * bh))),
                (max(1, int(round(0.375 * bw))), max(1, int(round(0.375 * bh)))),
                0,
                0,
                360,
                banner_color,
                1,
                cv2.LINE_AA,
            )
            tag_y = max(24, y - 8)
            cv2.rectangle(canvas, (x, tag_y - 20), (min(w, x + 235), tag_y + 4), banner_color, -1)
            cv2.putText(
                canvas,
                banner_text,
                (x + 6, tag_y - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (15, 15, 15) if verdict.is_live_3d_face else (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        # Biometric telemetry HUD panel (bottom-left)
        nose_s = f"{verdict.nose_tip_depth_mm:.1f} mm" if verdict.nose_tip_depth_mm is not None else "N/A"
        relief_s = (
            f"{verdict.nose_to_cheek_relief_mm:.1f} mm"
            if verdict.nose_to_cheek_relief_mm is not None
            else "N/A"
        )
        rms_s = (
            f"{verdict.plane_fit_rms_residual_mm:.2f} mm"
            if verdict.plane_fit_rms_residual_mm is not None
            else "N/A"
        )
        cov_s = f"{verdict.valid_depth_coverage * 100.0:.1f}%"
        lines = [
            f"3D LIVENESS: {banner_text}",
            f"Nose Z: {nose_s} | Relief: {relief_s}",
            f"SVD Plane RMS: {rms_s} | Cov: {cov_s}",
        ]
        if verdict.ir_skin_reflectance_ok is not None:
            lines.append(f"850nm IR Gate: {'PASS' if verdict.ir_skin_reflectance_ok else 'FAIL'}")
        if verdict.reject_reasons:
            lines.append(f"Reasons: {', '.join(verdict.reject_reasons)}")

        panel_h = 18 + 20 * len(lines)
        panel_y0 = max(0, h - panel_h - 8)
        overlay = canvas.copy()
        cv2.rectangle(overlay, (8, panel_y0), (min(w - 8, 430), h - 8), (16, 20, 26), -1)
        cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0.0, canvas)
        for idx, line in enumerate(lines):
            color = banner_color if idx == 0 else (230, 240, 250)
            cv2.putText(
                canvas,
                line,
                (16, panel_y0 + 22 + idx * 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                color,
                1,
                cv2.LINE_AA,
            )

        return canvas


__all__ = [
    "FACE_LANDMARKER_SPEC",
    "POSE_LANDMARKER_SPEC",
    "SKELETON_EDGES",
    "BodyGestureTracker3D",
    "FaceLivenessEngine3D",
    "ModelSpec",
    "OneEuroFilter3D",
    "analyze_pose_geometry",
    "compute_joint_angle_3d",
    "default_model_cache_dir",
    "ensure_model_asset",
    "map_rgb_pixel_to_depth_3d",
    "sample_median_depth_mm",
]
