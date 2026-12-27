"""Orbbec Astra Pro cross-platform 3D structured-light HAL & perception suite."""

from orbbec_pro.types import (
    AudioChunk,
    BodyPose3D,
    CameraIntrinsics,
    DepthFrame,
    DepthPrecision,
    DeviceTelemetry,
    IRFrame,
    Joint3D,
    LivenessVerdict,
    PointCloudData,
    RGBFrame,
    SoundDOA,
    StereoExtrinsics,
    SyncedFrameBundle,
)

__version__ = "0.1.3"

__all__ = [
    "__version__",
    "AudioChunk",
    "BodyPose3D",
    "CameraIntrinsics",
    "DepthFrame",
    "DepthPrecision",
    "DeviceTelemetry",
    "IRFrame",
    "Joint3D",
    "LivenessVerdict",
    "PointCloudData",
    "RGBFrame",
    "SoundDOA",
    "StereoExtrinsics",
    "SyncedFrameBundle",
]
