"""Orbbec Astra Pro cross-platform 3D structured-light HAL & perception suite."""

from __future__ import annotations

import importlib
from typing import Any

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

__version__ = "0.3.3"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AstraProCamera": ("orbbec_pro.hal", "AstraProCamera"),
    "OrbbecUVCCamera": ("orbbec_pro.rgb_uvc", "OrbbecUVCCamera"),
    "BodyGestureTracker3D": ("orbbec_pro.perception_3d", "BodyGestureTracker3D"),
    "FaceLivenessEngine3D": ("orbbec_pro.perception_3d", "FaceLivenessEngine3D"),
    "TabletopGraspPlanner3D": ("orbbec_pro.embodied_robotics", "TabletopGraspPlanner3D"),
    "MobileNavigationEngine3D": ("orbbec_pro.embodied_robotics", "MobileNavigationEngine3D"),
    "build_vla_scene_graph": ("orbbec_pro.embodied_robotics", "build_vla_scene_graph"),
    "MultiFrameMeshReconstructor3D": (
        "orbbec_pro.advanced_optics",
        "MultiFrameMeshReconstructor3D",
    ),
    "OpticalMicroMotionVibrometer": (
        "orbbec_pro.advanced_optics",
        "OpticalMicroMotionVibrometer",
    ),
    "CrossSpectralMaterialScanner": (
        "orbbec_pro.advanced_optics",
        "CrossSpectralMaterialScanner",
    ),
    "HDRDepthFusionEngine": ("orbbec_pro.embodied_advanced_apps", "HDRDepthFusionEngine"),
    "VolumetricSafetyFence3D": (
        "orbbec_pro.embodied_advanced_apps",
        "VolumetricSafetyFence3D",
    ),
    "VolumetricMetrologyInspector3D": (
        "orbbec_pro.embodied_advanced_apps",
        "VolumetricMetrologyInspector3D",
    ),
}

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
    *_LAZY_EXPORTS.keys(),
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    obj = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = obj
    return obj


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))
