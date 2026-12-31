"""Pure-Python ctypes bindings for Orbbec OpenNI2 C ABI (Linux & macOS).

Implements safe OpenNI2 driver discovery, log redirection, zero-copy-free frame
extraction, Orbbec extension property access (laser, LDP, IR gain/exposure,
serial number, camera params), and glibc 2.40+ teardown safety (never invoking
``oniShutdown`` on Linux prebuilt ``libOpenNI2.so``).
"""

from __future__ import annotations

import ctypes
import math
import os
import platform
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orbbec_pro.types import CameraIntrinsics, DEFAULT_DEPTH_INTRINSICS_640X480

# ---------------------------------------------------------------------------
# OpenNI2 C ABI constants (OniVersion.h, OniCEnums.h, OniCProperties.h)
# ---------------------------------------------------------------------------

ONI_API_VERSION = 2003
ONI_MAX_STR = 256

# OniStatus
ONI_STATUS_OK = 0
ONI_STATUS_ERROR = 1
ONI_STATUS_NOT_IMPLEMENTED = 2
ONI_STATUS_NOT_SUPPORTED = 3
ONI_STATUS_BAD_PARAMETER = 4
ONI_STATUS_OUT_OF_FLOW = 5
ONI_STATUS_NO_DEVICE = 6
ONI_STATUS_TIME_OUT = 102

ONI_STATUS_NAMES: dict[int, str] = {
    ONI_STATUS_OK: "ONI_STATUS_OK",
    ONI_STATUS_ERROR: "ONI_STATUS_ERROR",
    ONI_STATUS_NOT_IMPLEMENTED: "ONI_STATUS_NOT_IMPLEMENTED",
    ONI_STATUS_NOT_SUPPORTED: "ONI_STATUS_NOT_SUPPORTED",
    ONI_STATUS_BAD_PARAMETER: "ONI_STATUS_BAD_PARAMETER",
    ONI_STATUS_OUT_OF_FLOW: "ONI_STATUS_OUT_OF_FLOW",
    ONI_STATUS_NO_DEVICE: "ONI_STATUS_NO_DEVICE",
    ONI_STATUS_TIME_OUT: "ONI_STATUS_TIME_OUT",
    0x1001: "ONI_STATUS_DEVICE_IS_ALREADY_OPENED",
    0x1002: "ONI_STATUS_USB_DRIVER_NOT_FOUND",
    0x1003: "ONI_STATUS_USB_DEVICE_NOT_FOUND",
    0x1012: "ONI_STATUS_LIBUSB_ERROR_ACCESS",
    0x1013: "ONI_STATUS_LIBUSB_ERROR_NO_DEVICE",
    0x1014: "ONI_STATUS_LIBUSB_ERROR_IO",
    0x1016: "ONI_STATUS_LIBUSB_ERROR_BUSY",
}

# OniSensorType
ONI_SENSOR_IR = 1
ONI_SENSOR_COLOR = 2
ONI_SENSOR_DEPTH = 3

# OniPixelFormat
ONI_PIXEL_FORMAT_DEPTH_1_MM = 100
ONI_PIXEL_FORMAT_DEPTH_100_UM = 101
ONI_PIXEL_FORMAT_SHIFT_9_2 = 102
ONI_PIXEL_FORMAT_SHIFT_9_3 = 103
ONI_PIXEL_FORMAT_RGB888 = 200
ONI_PIXEL_FORMAT_YUV422 = 201
ONI_PIXEL_FORMAT_GRAY8 = 202
ONI_PIXEL_FORMAT_GRAY16 = 203
ONI_PIXEL_FORMAT_JPEG = 204
ONI_PIXEL_FORMAT_YUYV = 205

# OniImageRegistrationMode
ONI_IMAGE_REGISTRATION_OFF = 0
ONI_IMAGE_REGISTRATION_DEPTH_TO_COLOR = 1

# Device properties (OniCProperties.h)
ONI_DEVICE_PROPERTY_FIRMWARE_VERSION = 0
ONI_DEVICE_PROPERTY_DRIVER_VERSION = 1
ONI_DEVICE_PROPERTY_HARDWARE_VERSION = 2
ONI_DEVICE_PROPERTY_SERIAL_NUMBER = 3
ONI_DEVICE_PROPERTY_ERROR_STATE = 4
ONI_DEVICE_PROPERTY_IMAGE_REGISTRATION = 5

# Orbbec vendor extension properties
OBEXTENSION_ID_IR_GAIN = 11
OBEXTENSION_ID_IR_EXP = 12
OBEXTENSION_ID_LDP_EN = 13
OBEXTENSION_ID_CAM_PARAMS = 14
OBEXTENSION_ID_LASER_EN = 15
OBEXTENSION_ID_SERIALNUMBER = 16
OBEXTENSION_ID_DEVICETYPE = 17

# PrimeSense / PS1080 module & stream properties (PS1080.h)
XN_MODULE_PROPERTY_EMITTER_STATE = 0x1080E007
XN_MODULE_PROPERTY_APC_ENABLED = 0x1080FF91
XN_STREAM_PROPERTY_DCMOS_RCMOS_DISTANCE = 0x1080100F

# Stream properties
ONI_STREAM_PROPERTY_CROPPING = 0
ONI_STREAM_PROPERTY_HORIZONTAL_FOV = 1
ONI_STREAM_PROPERTY_VERTICAL_FOV = 2
ONI_STREAM_PROPERTY_VIDEO_MODE = 3
ONI_STREAM_PROPERTY_MAX_VALUE = 4
ONI_STREAM_PROPERTY_MIN_VALUE = 5
ONI_STREAM_PROPERTY_STRIDE = 6
ONI_STREAM_PROPERTY_MIRRORING = 7
ONI_STREAM_PROPERTY_NUMBER_OF_FRAMES = 8
ONI_STREAM_PROPERTY_AUTO_WHITE_BALANCE = 100
ONI_STREAM_PROPERTY_AUTO_EXPOSURE = 101
ONI_STREAM_PROPERTY_EXPOSURE = 102
ONI_STREAM_PROPERTY_GAIN = 103

# Log severities
ONI_LOG_VERBOSE = 0
ONI_LOG_INFO = 1
ONI_LOG_WARNING = 2
ONI_LOG_ERROR = 3
ONI_LOG_SEVERITY_NONE = 10


# ---------------------------------------------------------------------------
# OpenNI2 C Structures (OniCTypes.h)
# ---------------------------------------------------------------------------


class OniVersion(ctypes.Structure):
    _fields_ = [
        ("major", ctypes.c_int),
        ("minor", ctypes.c_int),
        ("maintenance", ctypes.c_int),
        ("build", ctypes.c_int),
    ]


class OniVideoMode(ctypes.Structure):
    _fields_ = [
        ("pixelFormat", ctypes.c_int),
        ("resolutionX", ctypes.c_int),
        ("resolutionY", ctypes.c_int),
        ("fps", ctypes.c_int),
    ]


class OniSensorInfo(ctypes.Structure):
    _fields_ = [
        ("sensorType", ctypes.c_int),
        ("numSupportedVideoModes", ctypes.c_int),
        ("pSupportedVideoModes", ctypes.POINTER(OniVideoMode)),
    ]


class OniDeviceInfo(ctypes.Structure):
    _fields_ = [
        ("uri", ctypes.c_char * ONI_MAX_STR),
        ("vendor", ctypes.c_char * ONI_MAX_STR),
        ("name", ctypes.c_char * ONI_MAX_STR),
        ("serialNumber", ctypes.c_char * ONI_MAX_STR),
        ("usbVendorId", ctypes.c_uint16),
        ("usbProductId", ctypes.c_uint16),
    ]


class OBCameraParams(ctypes.Structure):
    _fields_ = [
        ("l_intr_p", ctypes.c_float * 4),
        ("r_intr_p", ctypes.c_float * 4),
        ("r2l_r", ctypes.c_float * 9),
        ("r2l_t", ctypes.c_float * 3),
        ("l_k", ctypes.c_float * 5),
        ("r_k", ctypes.c_float * 5),
    ]


class OniFrame(ctypes.Structure):
    _fields_ = [
        ("dataSize", ctypes.c_int),
        ("data", ctypes.c_void_p),
        ("sensorType", ctypes.c_int),
        ("timestamp", ctypes.c_uint64),
        ("frameIndex", ctypes.c_int),
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("videoMode", OniVideoMode),
        ("croppingEnabled", ctypes.c_int),
        ("cropOriginX", ctypes.c_int),
        ("cropOriginY", ctypes.c_int),
        ("stride", ctypes.c_int),
    ]


# ---------------------------------------------------------------------------
# Exceptions & SDK discovery
# ---------------------------------------------------------------------------


class OpenNI2Error(RuntimeError):
    """Raised when an OpenNI2 C API call returns a non-OK status."""

    def __init__(self, message: str, status: int | None = None, extended: str = "") -> None:
        self.status = status
        self.extended = extended
        parts = [message]
        if status is not None:
            name = ONI_STATUS_NAMES.get(status, f"0x{status:x}")
            parts.append(f"status={status} ({name})")
        if extended:
            parts.append(f"detail={extended.strip()!r}")
        super().__init__(": ".join(parts))


def _lib_filename() -> str:
    if sys.platform == "darwin":
        return "libOpenNI2.dylib"
    return "libOpenNI2.so"


def _candidate_platform_tags() -> list[str]:
    machine = platform.machine().lower()
    if sys.platform == "darwin":
        tags = ["macos-universal2"]
        if machine in ("arm64", "aarch64"):
            tags.extend(["macos-arm64", "macos-x86_64"])
        else:
            tags.extend(["macos-x86_64", "macos-arm64"])
        return tags

    # Linux
    tags = [f"linux-{machine}"]
    if machine == "aarch64":
        tags.append("linux-arm64")
    elif machine == "arm64":
        tags.append("linux-aarch64")
    elif machine in ("amd64", "x86_64"):
        if "linux-x86_64" not in tags:
            tags.insert(0, "linux-x86_64")
    return tags


def find_openni2_dir() -> Path:
    """Locate the Orbbec OpenNI2 SDK directory containing libOpenNI2.so/.dylib."""
    lib_name = _lib_filename()
    searched: list[Path] = []

    env_dir = os.environ.get("ORBBEC_OPENNI2_DIR")
    if env_dir:
        p = Path(env_dir).expanduser().resolve()
        searched.append(p)
        if (p / lib_name).is_file():
            return p

    # Repo root relative to src/orbbec_pro/openni2_bindings.py
    repo_root = Path(__file__).resolve().parents[2]
    tags = _candidate_platform_tags()
    for base in (repo_root, Path.cwd()):
        for tag in tags:
            cand = (base / ".cache" / "openni2" / tag).resolve()
            if cand not in searched:
                searched.append(cand)
                if (cand / lib_name).is_file():
                    return cand

    system_candidates = [Path("/usr/local/lib/orbbec-openni2")]
    if sys.platform == "darwin":
        system_candidates.append(Path("/opt/homebrew/lib/orbbec-openni2"))

    for cand in system_candidates:
        if cand not in searched:
            searched.append(cand)
            if (cand / lib_name).is_file():
                return cand

    searched_str = ", ".join(str(p) for p in searched)
    raise RuntimeError(
        f"Orbbec OpenNI2 runtime ({lib_name}) not found. Searched: [{searched_str}]. "
        "Run './drivers/setup_openni2.sh' to stage the SDK or set ORBBEC_OPENNI2_DIR."
    )


def _decode_cstr(raw: bytes) -> str:
    return raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace").strip()


# ---------------------------------------------------------------------------
# Process-singleton OpenNI2 runtime
# ---------------------------------------------------------------------------

_RUNTIME_LOCK = threading.RLock()
_RUNTIME_INSTANCE: OpenNI2Runtime | None = None


class OpenNI2Runtime:
    """Process-singleton wrapper over libOpenNI2 C ABI.

    Keeps ``oniInitialize(2003)`` alive for the process lifetime and intentionally
    never calls ``oniShutdown()`` on Linux to avoid the glibc 2.40+ ``dlclose``
    ``munmap_chunk`` crash in Orbbec's prebuilt ``liborbbec.so``.
    """

    def __init__(self, sdk_dir: Path | None = None) -> None:
        self.sdk_dir = sdk_dir.resolve() if sdk_dir is not None else find_openni2_dir()
        self.lib_path = self.sdk_dir / _lib_filename()
        if not self.lib_path.is_file():
            raise RuntimeError(f"OpenNI2 library missing at {self.lib_path}")

        self._lib = ctypes.CDLL(str(self.lib_path))
        self._bind_prototypes()
        self._initialized = False
        self._initialize()

    def _bind_prototypes(self) -> None:
        lib = self._lib

        lib.oniInitialize.argtypes = [ctypes.c_int]
        lib.oniInitialize.restype = ctypes.c_int

        lib.oniGetVersion.argtypes = []
        lib.oniGetVersion.restype = OniVersion

        lib.oniGetExtendedError.argtypes = []
        lib.oniGetExtendedError.restype = ctypes.c_char_p

        lib.oniSetLogOutputFolder.argtypes = [ctypes.c_char_p]
        lib.oniSetLogOutputFolder.restype = ctypes.c_int

        lib.oniSetLogConsoleOutput.argtypes = [ctypes.c_int]
        lib.oniSetLogConsoleOutput.restype = ctypes.c_int

        lib.oniSetLogFileOutput.argtypes = [ctypes.c_int]
        lib.oniSetLogFileOutput.restype = ctypes.c_int

        lib.oniSetLogMinSeverity.argtypes = [ctypes.c_int]
        lib.oniSetLogMinSeverity.restype = ctypes.c_int

        lib.oniGetDeviceList.argtypes = [
            ctypes.POINTER(ctypes.POINTER(OniDeviceInfo)),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.oniGetDeviceList.restype = ctypes.c_int

        lib.oniReleaseDeviceList.argtypes = [ctypes.POINTER(OniDeviceInfo)]
        lib.oniReleaseDeviceList.restype = ctypes.c_int

        lib.oniWaitForAnyStream.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
        ]
        lib.oniWaitForAnyStream.restype = ctypes.c_int

        lib.oniDeviceOpen.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
        lib.oniDeviceOpen.restype = ctypes.c_int

        lib.oniDeviceClose.argtypes = [ctypes.c_void_p]
        lib.oniDeviceClose.restype = ctypes.c_int

        lib.oniDeviceGetInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(OniDeviceInfo)]
        lib.oniDeviceGetInfo.restype = ctypes.c_int

        lib.oniDeviceGetSensorInfo.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.oniDeviceGetSensorInfo.restype = ctypes.POINTER(OniSensorInfo)

        lib.oniDeviceCreateStream.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.oniDeviceCreateStream.restype = ctypes.c_int

        lib.oniDeviceSetProperty.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        lib.oniDeviceSetProperty.restype = ctypes.c_int

        lib.oniDeviceGetProperty.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.oniDeviceGetProperty.restype = ctypes.c_int

        lib.oniDeviceIsPropertySupported.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.oniDeviceIsPropertySupported.restype = ctypes.c_int

        lib.oniDeviceIsImageRegistrationModeSupported.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        lib.oniDeviceIsImageRegistrationModeSupported.restype = ctypes.c_int

        # structureio/OpenNI2 does not export oniDeviceSetImageRegistrationMode;
        # registration mode is toggled through ONI_DEVICE_PROPERTY_IMAGE_REGISTRATION.
        set_reg = getattr(lib, "oniDeviceSetImageRegistrationMode", None)
        if set_reg is not None:
            set_reg.argtypes = [ctypes.c_void_p, ctypes.c_int]
            set_reg.restype = ctypes.c_int

        lib.oniStreamDestroy.argtypes = [ctypes.c_void_p]
        lib.oniStreamDestroy.restype = None

        lib.oniStreamGetSensorInfo.argtypes = [ctypes.c_void_p]
        lib.oniStreamGetSensorInfo.restype = ctypes.POINTER(OniSensorInfo)

        lib.oniStreamStart.argtypes = [ctypes.c_void_p]
        lib.oniStreamStart.restype = ctypes.c_int

        lib.oniStreamStop.argtypes = [ctypes.c_void_p]
        lib.oniStreamStop.restype = None

        lib.oniStreamReadFrame.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.POINTER(OniFrame)),
        ]
        lib.oniStreamReadFrame.restype = ctypes.c_int

        lib.oniStreamSetProperty.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        lib.oniStreamSetProperty.restype = ctypes.c_int

        lib.oniStreamGetProperty.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.oniStreamGetProperty.restype = ctypes.c_int

        lib.oniStreamIsPropertySupported.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.oniStreamIsPropertySupported.restype = ctypes.c_int

        lib.oniFrameAddRef.argtypes = [ctypes.POINTER(OniFrame)]
        lib.oniFrameAddRef.restype = None

        lib.oniFrameRelease.argtypes = [ctypes.POINTER(OniFrame)]
        lib.oniFrameRelease.restype = None

    def _initialize(self) -> None:
        uid_suffix = f"_{os.getuid()}" if hasattr(os, "getuid") else ""
        log_dir = Path(tempfile.gettempdir()) / f"orbbec_openni_log{uid_suffix}"
        log_dir.mkdir(parents=True, exist_ok=True)

        # Redirect OpenNI2 logs away from caller cwd and silence console spam.
        self._lib.oniSetLogOutputFolder(str(log_dir).encode("utf-8"))
        self._lib.oniSetLogConsoleOutput(0)
        self._lib.oniSetLogFileOutput(0)
        self._lib.oniSetLogMinSeverity(ONI_LOG_SEVERITY_NONE)

        # OpenNI2 resolves ./OpenNI2/Drivers/liborbbec.so relative to OPENNI2_REDIST or cwd.
        os.environ["OPENNI2_REDIST"] = str(self.sdk_dir)
        orig_cwd = os.getcwd()
        try:
            os.chdir(self.sdk_dir)
            status = self._lib.oniInitialize(ONI_API_VERSION)
        finally:
            os.chdir(orig_cwd)

        if status != ONI_STATUS_OK:
            raise OpenNI2Error("oniInitialize failed", status, self.get_extended_error())

        # Re-apply log settings after initialization in case OpenNI.ini overrides them.
        self._lib.oniSetLogOutputFolder(str(log_dir).encode("utf-8"))
        self._lib.oniSetLogConsoleOutput(0)
        self._lib.oniSetLogFileOutput(0)
        self._lib.oniSetLogMinSeverity(ONI_LOG_SEVERITY_NONE)
        self._initialized = True

    @property
    def lib(self) -> ctypes.CDLL:
        return self._lib

    def get_extended_error(self) -> str:
        raw = self._lib.oniGetExtendedError()
        if not raw:
            return ""
        return raw.decode("utf-8", errors="replace")

    def get_version(self) -> tuple[int, int, int, int]:
        v = self._lib.oniGetVersion()
        return (int(v.major), int(v.minor), int(v.maintenance), int(v.build))

    def list_devices(self) -> list[dict[str, Any]]:
        """Enumerate connected OpenNI2 devices."""
        devices_ptr = ctypes.POINTER(OniDeviceInfo)()
        num_devices = ctypes.c_int(0)
        status = self._lib.oniGetDeviceList(ctypes.byref(devices_ptr), ctypes.byref(num_devices))
        if status != ONI_STATUS_OK:
            raise OpenNI2Error("oniGetDeviceList failed", status, self.get_extended_error())

        result: list[dict[str, Any]] = []
        try:
            for i in range(num_devices.value):
                info = devices_ptr[i]
                result.append(
                    {
                        "uri": _decode_cstr(info.uri),
                        "vendor": _decode_cstr(info.vendor),
                        "name": _decode_cstr(info.name),
                        "serial_number": _decode_cstr(info.serialNumber),
                        "usb_vid": int(info.usbVendorId),
                        "usb_pid": int(info.usbProductId),
                    }
                )
        finally:
            if bool(devices_ptr):
                self._lib.oniReleaseDeviceList(devices_ptr)
        return result

    def open_device(self, uri: str | None = None) -> OpenNI2Device:
        """Open an OpenNI2 device by URI (or first available device if uri is None)."""
        handle = ctypes.c_void_p()
        uri_bytes = uri.encode("utf-8") if uri else None
        status = self._lib.oniDeviceOpen(uri_bytes, ctypes.byref(handle))
        if status != ONI_STATUS_OK or not handle.value:
            raise OpenNI2Error(
                f"oniDeviceOpen({uri!r}) failed", status, self.get_extended_error()
            )
        return OpenNI2Device(self, handle)


def get_openni2_runtime(sdk_dir: Path | None = None) -> OpenNI2Runtime:
    """Return the process-singleton OpenNI2Runtime instance."""
    global _RUNTIME_INSTANCE
    with _RUNTIME_LOCK:
        if _RUNTIME_INSTANCE is None:
            _RUNTIME_INSTANCE = OpenNI2Runtime(sdk_dir=sdk_dir)
        return _RUNTIME_INSTANCE


# ---------------------------------------------------------------------------
# Device & Stream RAII Wrappers
# ---------------------------------------------------------------------------


class OpenNI2Device:
    """Managed wrapper around an ``OniDeviceHandle``."""

    def __init__(self, runtime: OpenNI2Runtime, handle: ctypes.c_void_p) -> None:
        self._rt = runtime
        self._handle: ctypes.c_void_p | None = handle

    @property
    def is_open(self) -> bool:
        return self._handle is not None and bool(self._handle.value)

    def _require_handle(self) -> ctypes.c_void_p:
        if self._handle is None or not self._handle.value:
            raise OpenNI2Error("OpenNI2Device is closed")
        return self._handle

    def get_info(self) -> dict[str, Any]:
        handle = self._require_handle()
        info = OniDeviceInfo()
        status = self._rt.lib.oniDeviceGetInfo(handle, ctypes.byref(info))
        if status != ONI_STATUS_OK:
            raise OpenNI2Error("oniDeviceGetInfo failed", status, self._rt.get_extended_error())
        return {
            "uri": _decode_cstr(info.uri),
            "vendor": _decode_cstr(info.vendor),
            "name": _decode_cstr(info.name),
            "serial_number": _decode_cstr(info.serialNumber),
            "usb_vid": int(info.usbVendorId),
            "usb_pid": int(info.usbProductId),
        }

    def get_supported_modes(self, sensor_type: int) -> list[tuple[int, int, int, int]]:
        """Return list of (pixel_format, width, height, fps) for sensor_type."""
        handle = self._require_handle()
        info_ptr = self._rt.lib.oniDeviceGetSensorInfo(handle, sensor_type)
        if not bool(info_ptr):
            return []
        info = info_ptr.contents
        modes: list[tuple[int, int, int, int]] = []
        for i in range(info.numSupportedVideoModes):
            m = info.pSupportedVideoModes[i]
            modes.append((int(m.pixelFormat), int(m.resolutionX), int(m.resolutionY), int(m.fps)))
        return modes

    def create_stream(self, sensor_type: int) -> OpenNI2Stream:
        handle = self._require_handle()
        stream_handle = ctypes.c_void_p()
        status = self._rt.lib.oniDeviceCreateStream(
            handle, sensor_type, ctypes.byref(stream_handle)
        )
        if status != ONI_STATUS_OK or not stream_handle.value:
            raise OpenNI2Error(
                f"oniDeviceCreateStream(sensor={sensor_type}) failed",
                status,
                self._rt.get_extended_error(),
            )
        return OpenNI2Stream(self._rt, stream_handle, sensor_type)

    def is_property_supported(self, property_id: int) -> bool:
        handle = self._require_handle()
        return bool(self._rt.lib.oniDeviceIsPropertySupported(handle, property_id))

    def get_property_int(self, property_id: int) -> int | None:
        handle = self._require_handle()
        val = ctypes.c_int(0)
        size = ctypes.c_int(ctypes.sizeof(val))
        status = self._rt.lib.oniDeviceGetProperty(
            handle, property_id, ctypes.byref(val), ctypes.byref(size)
        )
        if status != ONI_STATUS_OK:
            return None
        return int(val.value)

    def set_property_int(self, property_id: int, value: int) -> bool:
        handle = self._require_handle()
        val = ctypes.c_int(int(value))
        status = self._rt.lib.oniDeviceSetProperty(
            handle, property_id, ctypes.byref(val), ctypes.sizeof(val)
        )
        return status == ONI_STATUS_OK

    def get_property_uint64(self, property_id: int) -> int | None:
        handle = self._require_handle()
        val = ctypes.c_uint64(0)
        size = ctypes.c_int(ctypes.sizeof(val))
        status = self._rt.lib.oniDeviceGetProperty(
            handle, property_id, ctypes.byref(val), ctypes.byref(size)
        )
        if status != ONI_STATUS_OK:
            return None
        return int(val.value)

    def set_property_uint64(self, property_id: int, value: int) -> bool:
        handle = self._require_handle()
        val = ctypes.c_uint64(int(value))
        status = self._rt.lib.oniDeviceSetProperty(
            handle, property_id, ctypes.byref(val), ctypes.sizeof(val)
        )
        return status == ONI_STATUS_OK

    def get_property_str(self, property_id: int, buf_size: int = 256) -> str | None:
        handle = self._require_handle()
        buf = ctypes.create_string_buffer(buf_size)
        size = ctypes.c_int(buf_size)
        status = self._rt.lib.oniDeviceGetProperty(
            handle, property_id, buf, ctypes.byref(size)
        )
        if status != ONI_STATUS_OK:
            return None
        text = _decode_cstr(buf.raw[: max(0, min(size.value, buf_size))])
        return text if text else None

    def get_camera_params(self) -> OBCameraParams | None:
        handle = self._require_handle()
        params = OBCameraParams()
        size = ctypes.c_int(ctypes.sizeof(params))
        status = self._rt.lib.oniDeviceGetProperty(
            handle, OBEXTENSION_ID_CAM_PARAMS, ctypes.byref(params), ctypes.byref(size)
        )
        if status != ONI_STATUS_OK:
            return None
        return params

    def is_registration_supported(
        self, mode: int = ONI_IMAGE_REGISTRATION_DEPTH_TO_COLOR
    ) -> bool:
        handle = self._require_handle()
        return bool(self._rt.lib.oniDeviceIsImageRegistrationModeSupported(handle, mode))

    def set_registration_mode(self, mode: int) -> bool:
        handle = self._require_handle()
        set_reg = getattr(self._rt.lib, "oniDeviceSetImageRegistrationMode", None)
        if set_reg is not None:
            status = set_reg(handle, mode)
            return status == ONI_STATUS_OK
        return self.set_property_int(ONI_DEVICE_PROPERTY_IMAGE_REGISTRATION, int(mode))

    def close(self) -> None:
        """Close the OpenNI2 device handle cleanly (releases USB interface 0)."""
        if self._handle is not None and self._handle.value:
            handle = self._handle
            self._handle = None
            self._rt.lib.oniDeviceClose(handle)


class OpenNI2Stream:
    """Managed wrapper around an ``OniStreamHandle``."""

    def __init__(
        self, runtime: OpenNI2Runtime, handle: ctypes.c_void_p, sensor_type: int
    ) -> None:
        self._rt = runtime
        self._handle: ctypes.c_void_p | None = handle
        self.sensor_type = sensor_type
        self._started = False

    @property
    def is_valid(self) -> bool:
        return self._handle is not None and bool(self._handle.value)

    @property
    def is_started(self) -> bool:
        return self._started

    def _require_handle(self) -> ctypes.c_void_p:
        if self._handle is None or not self._handle.value:
            raise OpenNI2Error("OpenNI2Stream is destroyed")
        return self._handle

    def get_supported_modes(self) -> list[tuple[int, int, int, int]]:
        handle = self._require_handle()
        info_ptr = self._rt.lib.oniStreamGetSensorInfo(handle)
        if not bool(info_ptr):
            return []
        info = info_ptr.contents
        return [
            (
                int(info.pSupportedVideoModes[i].pixelFormat),
                int(info.pSupportedVideoModes[i].resolutionX),
                int(info.pSupportedVideoModes[i].resolutionY),
                int(info.pSupportedVideoModes[i].fps),
            )
            for i in range(info.numSupportedVideoModes)
        ]

    def get_video_mode(self) -> OniVideoMode:
        handle = self._require_handle()
        mode = OniVideoMode()
        size = ctypes.c_int(ctypes.sizeof(mode))
        status = self._rt.lib.oniStreamGetProperty(
            handle, ONI_STREAM_PROPERTY_VIDEO_MODE, ctypes.byref(mode), ctypes.byref(size)
        )
        if status != ONI_STATUS_OK:
            raise OpenNI2Error(
                "oniStreamGetProperty(VIDEO_MODE) failed",
                status,
                self._rt.get_extended_error(),
            )
        return mode

    def set_video_mode(
        self, width: int, height: int, fps: int, pixel_format: int
    ) -> None:
        handle = self._require_handle()
        mode = OniVideoMode(
            pixelFormat=int(pixel_format),
            resolutionX=int(width),
            resolutionY=int(height),
            fps=int(fps),
        )
        status = self._rt.lib.oniStreamSetProperty(
            handle,
            ONI_STREAM_PROPERTY_VIDEO_MODE,
            ctypes.byref(mode),
            ctypes.sizeof(mode),
        )
        if status != ONI_STATUS_OK:
            raise OpenNI2Error(
                f"set_video_mode({width}x{height}@{fps}, fmt={pixel_format}) failed",
                status,
                self._rt.get_extended_error(),
            )

    def set_mirroring(self, enabled: bool) -> bool:
        handle = self._require_handle()
        val = ctypes.c_int(1 if enabled else 0)
        status = self._rt.lib.oniStreamSetProperty(
            handle, ONI_STREAM_PROPERTY_MIRRORING, ctypes.byref(val), ctypes.sizeof(val)
        )
        return status == ONI_STATUS_OK

    def get_property_float(self, property_id: int) -> float | None:
        handle = self._require_handle()
        val = ctypes.c_float(0.0)
        size = ctypes.c_int(ctypes.sizeof(val))
        status = self._rt.lib.oniStreamGetProperty(
            handle, property_id, ctypes.byref(val), ctypes.byref(size)
        )
        if status != ONI_STATUS_OK:
            return None
        fval = float(val.value)
        if not math.isfinite(fval):
            return None
        return fval

    def get_property_double(self, property_id: int) -> float | None:
        handle = self._require_handle()
        val = ctypes.c_double(0.0)
        size = ctypes.c_int(ctypes.sizeof(val))
        status = self._rt.lib.oniStreamGetProperty(
            handle, property_id, ctypes.byref(val), ctypes.byref(size)
        )
        if status != ONI_STATUS_OK:
            return None
        dval = float(val.value)
        if not math.isfinite(dval):
            return None
        return dval

    def get_fov(self) -> tuple[float | None, float | None]:
        """Return (hfov_rad, vfov_rad) from OpenNI2 stream properties."""
        hfov = self.get_property_float(ONI_STREAM_PROPERTY_HORIZONTAL_FOV)
        vfov = self.get_property_float(ONI_STREAM_PROPERTY_VERTICAL_FOV)
        return (hfov, vfov)

    def get_intrinsics(self, width: int, height: int) -> CameraIntrinsics:
        """Build CameraIntrinsics from stream FOV properties with safe fallback."""
        hfov, vfov = self.get_fov()
        if (
            hfov is not None
            and vfov is not None
            and 0.1 < hfov < math.pi - 0.1
            and 0.1 < vfov < math.pi - 0.1
        ):
            fx = float(width) / (2.0 * math.tan(hfov / 2.0))
            fy = float(height) / (2.0 * math.tan(vfov / 2.0))
            if math.isfinite(fx) and math.isfinite(fy) and fx > 0.0 and fy > 0.0:
                return CameraIntrinsics(
                    width=width,
                    height=height,
                    fx=fx,
                    fy=fy,
                    cx=width / 2.0,
                    cy=height / 2.0,
                    hfov_rad=hfov,
                    vfov_rad=vfov,
                )
        return DEFAULT_DEPTH_INTRINSICS_640X480.scaled(width, height)

    def start(self) -> None:
        handle = self._require_handle()
        if self._started:
            return
        status = self._rt.lib.oniStreamStart(handle)
        if status != ONI_STATUS_OK:
            raise OpenNI2Error("oniStreamStart failed", status, self._rt.get_extended_error())
        self._started = True

    def stop(self) -> None:
        if self._handle is not None and self._handle.value and self._started:
            self._rt.lib.oniStreamStop(self._handle)
            self._started = False

    def destroy(self) -> None:
        """Strictly stop and destroy the stream handle."""
        if self._handle is not None and self._handle.value:
            self.stop()
            handle = self._handle
            self._handle = None
            self._rt.lib.oniStreamDestroy(handle)

    def read_frame_u16(
        self, timeout_ms: int = 1500
    ) -> tuple[NDArray[np.uint16], int, int, int]:
        """Read a single 16-bit frame (Depth or Gray16 IR).

        Returns:
            (data_u16_copy, device_timestamp_us, frame_index, pixel_format)

        Always copies frame memory BEFORE invoking ``oniFrameRelease`` so no
        dangling pointer can ever escape.
        """
        handle = self._require_handle()
        streams_arr = (ctypes.c_void_p * 1)(handle)
        ready_idx = ctypes.c_int(-1)
        wait_status = self._rt.lib.oniWaitForAnyStream(
            streams_arr, 1, ctypes.byref(ready_idx), int(timeout_ms)
        )
        if wait_status == ONI_STATUS_TIME_OUT:
            raise TimeoutError(
                f"Timed out after {timeout_ms} ms waiting for OpenNI2 stream "
                f"(sensor={self.sensor_type})"
            )
        if wait_status != ONI_STATUS_OK:
            raise OpenNI2Error(
                "oniWaitForAnyStream failed", wait_status, self._rt.get_extended_error()
            )

        frame_ptr = ctypes.POINTER(OniFrame)()
        read_status = self._rt.lib.oniStreamReadFrame(handle, ctypes.byref(frame_ptr))
        if read_status != ONI_STATUS_OK or not bool(frame_ptr):
            raise OpenNI2Error(
                "oniStreamReadFrame failed", read_status, self._rt.get_extended_error()
            )

        try:
            frame = frame_ptr.contents
            width = int(frame.width)
            height = int(frame.height)
            stride = int(frame.stride)
            data_size = int(frame.dataSize)
            ts_us = int(frame.timestamp)
            frame_idx = int(frame.frameIndex)
            pixel_fmt = int(frame.videoMode.pixelFormat)

            if not frame.data or width <= 0 or height <= 0:
                raise OpenNI2Error("Received empty or invalid OniFrame buffer")

            row_bytes = width * 2
            expected_bytes = height * max(stride, row_bytes)
            if data_size < height * row_bytes:
                raise OpenNI2Error(
                    f"Unexpected OniFrame dataSize={data_size} for {width}x{height} uint16"
                )

            raw_bytes = ctypes.string_at(frame.data, min(data_size, expected_bytes))
            if stride == row_bytes or stride <= 0:
                arr = np.frombuffer(raw_bytes, dtype=np.uint16, count=width * height).reshape(
                    (height, width)
                )
                copied = np.array(arr, dtype=np.uint16, copy=True)
            else:
                u8 = np.frombuffer(raw_bytes, dtype=np.uint8, count=height * stride).reshape(
                    (height, stride)
                )
                row_slice = np.ascontiguousarray(u8[:, :row_bytes])
                copied = np.array(
                    row_slice.view(np.uint16).reshape((height, width)),
                    dtype=np.uint16,
                    copy=True,
                )
            return copied, ts_us, frame_idx, pixel_fmt
        finally:
            self._rt.lib.oniFrameRelease(frame_ptr)
