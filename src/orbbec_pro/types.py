"""Cross-module immutable data structures & interface contracts for orbbec-pro."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray


class DepthPrecision(str, Enum):
    """Supported Astra Pro OpenNI2 depth pixel precision modes."""

    MM_1 = "1mm"          # ONI_PIXEL_FORMAT_DEPTH_1_MM (100): uint16 units of 1.0 mm
    UM_100 = "100um"      # ONI_PIXEL_FORMAT_DEPTH_100_UM (101): uint16 units of 0.1 mm


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsic matrix parameters at a specific resolution."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    hfov_rad: float = 1.0226
    vfov_rad: float = 0.796616

    def scaled(self, target_width: int, target_height: int) -> CameraIntrinsics:
        """Scale intrinsics proportionally to another resolution."""
        sx = target_width / float(self.width)
        sy = target_height / float(self.height)
        return CameraIntrinsics(
            width=target_width,
            height=target_height,
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=self.cx * sx,
            cy=self.cy * sy,
            hfov_rad=self.hfov_rad,
            vfov_rad=self.vfov_rad,
        )

    def scaled_square_pixels(self, target_width: int, target_height: int) -> CameraIntrinsics:
        """Scale intrinsics preserving square pixels (horizontal FOV lock + vertical center crop)."""
        if target_width == self.width and target_height == self.height:
            return self
        sx = target_width / float(self.width)
        new_fx = self.fx * sx
        new_fy = self.fy * sx
        new_vfov = 2.0 * math.atan(float(target_height) / (2.0 * new_fy))
        return CameraIntrinsics(
            width=target_width,
            height=target_height,
            fx=new_fx,
            fy=new_fy,
            cx=target_width / 2.0,
            cy=target_height / 2.0,
            hfov_rad=self.hfov_rad,
            vfov_rad=new_vfov,
        )


@dataclass(frozen=True)
class StereoExtrinsics:
    """Rigid transformation P_rgb = R @ P_depth + t_mm mapping 3D depth points (mm) into RGB camera frame."""

    rotation: NDArray[np.float64]        # shape (3, 3)
    translation_mm: NDArray[np.float64]  # shape (3,), nominal Astra Pro baseline [-26.3, 0.0, 0.0] mm

    @classmethod
    def astra_pro_nominal(cls, baseline_x_mm: float = -26.3) -> StereoExtrinsics:
        """Factory nominal extrinsics for Orbbec Astra Pro (RGB sensor ~26.3mm offset from IR/Depth receiver)."""
        return cls(
            rotation=np.eye(3, dtype=np.float64),
            translation_mm=np.array([baseline_x_mm, 0.0, 0.0], dtype=np.float64),
        )


# Empirically verified defaults on Orbbec Astra Pro (2bc5:0403 + 2bc5:0501)
DEFAULT_DEPTH_INTRINSICS_640X480 = CameraIntrinsics(
    width=640,
    height=480,
    fx=570.342,
    fy=570.342,
    cx=320.0,
    cy=240.0,
    hfov_rad=1.0226,
    vfov_rad=0.796616,
)

# Standard 640x480 UVC RGB sensor (~60 deg HFOV nominal on Astra Pro HD OV/Sonix module)
DEFAULT_RGB_INTRINSICS_640X480 = CameraIntrinsics(
    width=640,
    height=480,
    fx=554.256,
    fy=554.256,
    cx=320.0,
    cy=240.0,
    hfov_rad=1.0472,
    vfov_rad=0.8150,
)


@dataclass
class DepthFrame:
    """Single depth frame captured from Astra Pro (2bc5:0403)."""

    raw: NDArray[np.uint16]              # shape (H, W), raw sensor units (1mm or 0.1mm)
    depth_mm: NDArray[np.float32]        # shape (H, W), metric millimeters (0.0 where invalid)
    precision: DepthPrecision
    timestamp_ns: int                    # host time.monotonic_ns()
    device_timestamp_us: int             # OpenNI2 hardware timestamp (us)
    frame_index: int
    intrinsics: CameraIntrinsics

    @property
    def valid_mask(self) -> NDArray[np.bool_]:
        return self.depth_mm > 0.0

    @property
    def valid_ratio(self) -> float:
        return float(np.count_nonzero(self.depth_mm > 0.0)) / float(self.depth_mm.size)


@dataclass
class IRFrame:
    """Single 850nm infrared frame (active laser speckle when laser=ON, passive NIR when laser=OFF)."""

    ir_u16: NDArray[np.uint16]           # shape (H, W), Gray16 raw IR intensity
    laser_enabled: bool | None
    timestamp_ns: int
    device_timestamp_us: int
    frame_index: int


@dataclass
class RGBFrame:
    """Single UVC color frame captured from Astra Pro HD Camera (2bc5:0501)."""

    bgr: NDArray[np.uint8]               # shape (H, W, 3), OpenCV BGR uint8
    timestamp_ns: int                    # host time.monotonic_ns()
    frame_index: int
    intrinsics: CameraIntrinsics


@dataclass
class SyncedFrameBundle:
    """Time-synchronized RGB + Depth (+ optional IR) bundle."""

    depth: DepthFrame
    rgb: RGBFrame | None = None
    ir: IRFrame | None = None
    rgb_depth_skew_ms: float | None = None


@dataclass
class DeviceTelemetry:
    """Hardware identity, firmware, and actuator states of the connected Orbbec Astra Pro."""

    uri: str
    vendor: str
    name: str
    serial_number: str
    firmware_version: str
    usb_vid: int
    usb_pid: int
    rgb_device_path: str | None
    audio_alsa_device: str | None
    laser_enabled: bool | None
    ldp_enabled: bool | None
    ir_gain: int | None
    ir_exposure: int | None
    registration_supported: bool
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class AudioChunk:
    """Dual-channel 16kHz PCM capture from Astra Pro built-in stereo microphone array."""

    samples_i16: NDArray[np.int16]       # shape (N, 2), CH0=left, CH1=right
    sample_rate: int                     # 16000 Hz
    timestamp_ns: int


@dataclass
class SoundDOA:
    """Acoustic Direction-of-Arrival & level analysis from dual-mic array via GCC-PHAT."""

    azimuth_deg: float                   # [-90.0, +90.0], 0.0 = broadside center
    tdoa_us: float                       # inter-mic delay in microseconds
    confidence: float                    # [0.0, 1.0] GCC-PHAT peak sharpness
    rms_left_dbfs: float
    rms_right_dbfs: float
    peak_dbfs: float
    dominant_freq_hz: float


@dataclass
class PointCloudData:
    """3D metric point cloud in millimeters with optional per-point RGB color."""

    points_xyz_mm: NDArray[np.float32]   # shape (N, 3), X right, Y down (or up per convention), Z forward (mm)
    colors_rgb: NDArray[np.uint8] | None # shape (N, 3), uint8 [R, G, B]
    uv_depth: NDArray[np.int32] | None = None  # shape (N, 2), source pixel (u, v)


@dataclass
class Joint3D:
    """Single 2D+3D body/hand landmark lifted into metric camera coordinates."""

    name: str
    u_px: float
    v_px: float
    x_mm: float
    y_mm: float
    z_mm: float
    visibility: float
    depth_valid: bool


@dataclass
class BodyPose3D:
    """Detected human 3D skeleton, ergonomic angles, and spatial zone triggers."""

    joints: dict[str, Joint3D]
    torso_distance_mm: float | None
    joint_angles_deg: dict[str, float]
    active_gestures: list[str]
    timestamp_ns: int


@dataclass
class LivenessVerdict:
    """3D Structured-Light Face Anti-Spoofing verdict & biometric depth cues."""

    is_live_3d_face: bool
    face_detected: bool
    confidence: float
    reject_reasons: list[str]
    face_bbox_xywh: tuple[int, int, int, int] | None
    nose_tip_depth_mm: float | None
    nose_to_cheek_relief_mm: float | None
    plane_fit_rms_residual_mm: float | None
    valid_depth_coverage: float
    ir_skin_reflectance_ok: bool | None = None
