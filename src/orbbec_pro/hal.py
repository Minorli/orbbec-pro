"""High-level Hardware Abstraction Layer (HAL) for Orbbec Astra Pro.

Unifies the OpenNI2 Depth/IR structured-light sensor (2bc5:0403) and the UVC
RGB HD camera (2bc5:0501) into a single thread-safe ``AstraProCamera``
interface supporting:

- Dynamic ``100um`` sub-millimeter and ``1mm`` metric Depth streaming
- Synchronized RGB + Depth (+ optional concurrent or time-multiplexed IR)
- Hardware telemetry (serial number, firmware, USB VID/PID, ALSA mic detection)
- 850nm laser projector control (handling MX400 firmware APC interaction so
  passive 850nm NIR captures are reliably speckle-free)
- Active vs Passive 850nm IR capture pair for anti-spoofing & material analysis
"""

from __future__ import annotations

import ctypes
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from orbbec_pro import openni2_bindings as oni
from orbbec_pro.openni2_bindings import find_openni2_dir
from orbbec_pro.rgb_uvc import OrbbecUVCCamera, discover_orbbec_uvc_device
from orbbec_pro.types import (
    CameraIntrinsics,
    DEFAULT_DEPTH_INTRINSICS_640X480,
    DepthFrame,
    DepthPrecision,
    DeviceTelemetry,
    IRFrame,
    RGBFrame,
    StereoExtrinsics,
    SyncedFrameBundle,
)


def _pixel_format_for_precision(precision: DepthPrecision) -> int:
    if precision == DepthPrecision.UM_100:
        return oni.ONI_PIXEL_FORMAT_DEPTH_100_UM
    return oni.ONI_PIXEL_FORMAT_DEPTH_1_MM


def _stream_get_property_int(stream: Any, property_id: int) -> int | None:
    """Read an integer OpenNI2 stream property via wrapper method or bound C API."""
    if hasattr(stream, "get_property_int"):
        return stream.get_property_int(property_id)
    if not (hasattr(stream, "_rt") and hasattr(stream, "_require_handle")):
        return None
    if hasattr(stream, "is_valid") and not stream.is_valid:
        return None
    handle = stream._require_handle()
    val = ctypes.c_int(0)
    size = ctypes.c_int(ctypes.sizeof(val))
    status = stream._rt.lib.oniStreamGetProperty(
        handle, int(property_id), ctypes.byref(val), ctypes.byref(size)
    )
    if status != oni.ONI_STATUS_OK:
        return None
    return int(val.value)


def _stream_set_property_int(stream: Any, property_id: int, value: int) -> bool:
    """Write an integer OpenNI2 stream property via wrapper method or bound C API."""
    if hasattr(stream, "set_property_int"):
        return bool(stream.set_property_int(property_id, int(value)))
    if not (hasattr(stream, "_rt") and hasattr(stream, "_require_handle")):
        return False
    if hasattr(stream, "is_valid") and not stream.is_valid:
        return False
    handle = stream._require_handle()
    val = ctypes.c_int(int(value))
    status = stream._rt.lib.oniStreamSetProperty(
        handle, int(property_id), ctypes.byref(val), ctypes.sizeof(val)
    )
    return status == oni.ONI_STATUS_OK


def _detect_astra_alsa_device() -> str | None:
    """Detect the Astra Pro built-in stereo microphone ALSA device on Linux."""
    if Path("/proc/asound/Pro").exists():
        return "hw:Pro,0"
    cards_file = Path("/proc/asound/cards")
    if cards_file.is_file():
        try:
            text = cards_file.read_text(encoding="utf-8", errors="ignore")
            for line in text.splitlines():
                if "astra pro" in line.lower() or "[pro" in line.lower():
                    parts = line.strip().split()
                    if parts and parts[0].isdigit():
                        return f"hw:{parts[0]},0"
        except OSError:
            pass
    return None


class AstraProCamera:
    """Unified thread-safe HAL for Orbbec Astra Pro (Depth + IR + UVC RGB)."""

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        rgb_width: int = 640,
        rgb_height: int = 480,
        precision: DepthPrecision = DepthPrecision.UM_100,
        enable_depth: bool = True,
        enable_rgb: bool = True,
        enable_ir: bool = False,
        extrinsics: StereoExtrinsics | None = None,
        ir_width: int | None = None,
        ir_height: int | None = None,
        ir_fps: int | None = None,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.ir_width = int(ir_width) if ir_width is not None else self.width
        self.ir_height = int(ir_height) if ir_height is not None else self.height
        self.ir_fps = int(ir_fps) if ir_fps is not None else self.fps
        self.rgb_width = int(rgb_width)
        self.rgb_height = int(rgb_height)
        self.precision = DepthPrecision(precision)
        self.enable_depth = bool(enable_depth)
        self.enable_rgb = bool(enable_rgb)
        self.enable_ir = bool(enable_ir)
        self._explicit_extrinsics = extrinsics is not None
        self.extrinsics = (
            extrinsics if extrinsics is not None else StereoExtrinsics.astra_pro_nominal()
        )

        self._lock = threading.RLock()
        self._runtime: oni.OpenNI2Runtime | None = None
        self._device: oni.OpenNI2Device | None = None
        self._depth_stream: oni.OpenNI2Stream | None = None
        self._ir_stream: oni.OpenNI2Stream | None = None
        self._uvc: OrbbecUVCCamera | None = None

        self._depth_intrinsics: CameraIntrinsics = (
            DEFAULT_DEPTH_INTRINSICS_640X480.scaled(self.width, self.height)
        )
        self._device_info: dict[str, Any] = {}
        self._laser_state: bool | None = None
        self._ir_concurrent_supported: bool = True
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def uvc_camera(self) -> OrbbecUVCCamera | None:
        """Access the underlying UVC RGB camera instance (e.g., for V4L2 controls)."""
        return self._uvc

    @property
    def depth_intrinsics(self) -> CameraIntrinsics:
        return self._depth_intrinsics

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Open OpenNI2 Depth/IR and UVC RGB streams."""
        with self._lock:
            if self._running:
                return
            try:
                self._runtime = oni.get_openni2_runtime()
                self._device = self._runtime.open_device()
                self._device_info = self._device.get_info()

                # Determine initial laser state (APC defaults to 1 / laser ON at boot).
                apc = self._device.get_property_uint64(oni.XN_MODULE_PROPERTY_APC_ENABLED)
                self._laser_state = True if apc is None else bool(apc)

                if self.enable_depth:
                    self._start_depth_stream_locked()

                if self.enable_ir:
                    self._start_ir_stream_locked()

                if self.enable_rgb:
                    self._uvc = OrbbecUVCCamera(
                        width=self.rgb_width,
                        height=self.rgb_height,
                        fps=self.fps,
                    )
                    self._uvc.start()

                self._running = True
            except Exception:
                self.stop()
                raise

    def _start_depth_stream_locked(self) -> None:
        assert self._device is not None
        ds = self._device.create_stream(oni.ONI_SENSOR_DEPTH)
        try:
            ds.set_video_mode(
                self.width,
                self.height,
                self.fps,
                _pixel_format_for_precision(self.precision),
            )
            ds.set_mirroring(False)
            self._depth_intrinsics = ds.get_intrinsics(self.width, self.height)
            ds.start()
            if not self._explicit_extrinsics:
                dcrc_cm = ds.get_property_double(
                    oni.XN_STREAM_PROPERTY_DCMOS_RCMOS_DISTANCE
                )
                if dcrc_cm is not None and 0.5 <= dcrc_cm <= 10.0:
                    self.extrinsics = StereoExtrinsics.astra_pro_nominal(
                        -round(dcrc_cm * 10.0, 2)
                    )
            self._depth_stream = ds
        except Exception:
            ds.destroy()
            raise

    def _configure_ir_stream_locked(self, stream: oni.OpenNI2Stream) -> None:
        """Configure IR video mode using (ir_width, ir_height, ir_fps) with Depth-res fallback."""
        try:
            stream.set_video_mode(
                self.ir_width,
                self.ir_height,
                self.ir_fps,
                oni.ONI_PIXEL_FORMAT_GRAY16,
            )
        except oni.OpenNI2Error:
            if (self.ir_width, self.ir_height, self.ir_fps) != (
                self.width,
                self.height,
                self.fps,
            ):
                stream.set_video_mode(
                    self.width,
                    self.height,
                    self.fps,
                    oni.ONI_PIXEL_FORMAT_GRAY16,
                )
                self.ir_width = self.width
                self.ir_height = self.height
                self.ir_fps = self.fps
            else:
                raise
        stream.set_mirroring(False)

    def _start_ir_stream_locked(self) -> None:
        """Attempt concurrent IR streaming; gracefully degrade to time-multiplexing if unsupported."""
        assert self._device is not None
        irs = self._device.create_stream(oni.ONI_SENSOR_IR)
        try:
            self._configure_ir_stream_locked(irs)
            try:
                irs.start()
            except oni.OpenNI2Error:
                if (self.ir_width, self.ir_height, self.ir_fps) != (
                    self.width,
                    self.height,
                    self.fps,
                ):
                    irs.set_video_mode(
                        self.width,
                        self.height,
                        self.fps,
                        oni.ONI_PIXEL_FORMAT_GRAY16,
                    )
                    self.ir_width = self.width
                    self.ir_height = self.height
                    self.ir_fps = self.fps
                    irs.start()
                else:
                    raise
            self._ir_stream = irs
            self._ir_concurrent_supported = True
        except oni.OpenNI2Error:
            irs.destroy()
            if self._depth_stream is not None and self._depth_stream.is_started:
                # Some PrimeSense/MX400 firmware revisions disallow simultaneous
                # Depth+IR CMOS readout; fall back to transparent stream-switching.
                self._ir_concurrent_supported = False
                self._ir_stream = None
            else:
                raise

    def stop(self) -> None:
        """Strictly tear down UVC RGB, OpenNI2 streams, and device handle.

        Never calls ``oniShutdown()`` so Linux glibc 2.40+ teardown stays crash-free.
        """
        with self._lock:
            self._running = False

            if self._uvc is not None:
                try:
                    self._uvc.stop()
                finally:
                    self._uvc = None

            if self._ir_stream is not None:
                try:
                    self._ir_stream.destroy()
                finally:
                    self._ir_stream = None

            if self._depth_stream is not None:
                try:
                    self._depth_stream.destroy()
                finally:
                    self._depth_stream = None

            if self._device is not None:
                try:
                    # Restore laser/APC ON before closing so subsequent sessions
                    # do not inherit a disabled structured-light projector.
                    if self._laser_state is False:
                        self._device.set_property_uint64(
                            oni.XN_MODULE_PROPERTY_APC_ENABLED, 1
                        )
                        ok = self._device.set_property_int(
                            oni.OBEXTENSION_ID_LASER_EN, 1
                        )
                        if not ok:
                            self._device.set_property_uint64(
                                oni.XN_MODULE_PROPERTY_EMITTER_STATE, 1
                            ) or self._device.set_property_int(
                                oni.XN_MODULE_PROPERTY_EMITTER_STATE, 1
                            )
                        self._laser_state = True
                except Exception:
                    pass
                try:
                    self._device.close()
                finally:
                    self._device = None

    def __enter__(self) -> AstraProCamera:
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()

    # ------------------------------------------------------------------
    # Telemetry & Hardware Controls
    # ------------------------------------------------------------------

    def _require_device(self) -> oni.OpenNI2Device:
        if self._device is None or not self._device.is_open:
            raise RuntimeError("AstraProCamera is not started")
        return self._device

    def get_telemetry(self) -> DeviceTelemetry:
        """Query hardware identity, firmware, RGB/audio paths, and actuator states."""
        with self._lock:
            dev = self._require_device()
            info = self._device_info or dev.get_info()

            serial = (
                dev.get_property_str(oni.ONI_DEVICE_PROPERTY_SERIAL_NUMBER)
                or dev.get_property_str(oni.OBEXTENSION_ID_SERIALNUMBER)
                or info.get("serial_number", "")
            )
            firmware = (
                dev.get_property_str(oni.ONI_DEVICE_PROPERTY_FIRMWARE_VERSION) or ""
            )

            rgb_path: str | None = None
            if self._uvc is not None:
                rgb_path = self._uvc.device_path
            else:
                discovered = discover_orbbec_uvc_device()
                if isinstance(discovered, str):
                    rgb_path = discovered
                elif isinstance(discovered, int):
                    rgb_path = f"avfoundation:{discovered}"

            openni_ver = (
                ".".join(str(x) for x in self._runtime.get_version())
                if self._runtime is not None
                else ""
            )

            return DeviceTelemetry(
                uri=str(info.get("uri", "")),
                vendor=str(info.get("vendor", "")),
                name=str(info.get("name", "")),
                serial_number=str(serial),
                firmware_version=str(firmware),
                usb_vid=int(info.get("usb_vid", 0)),
                usb_pid=int(info.get("usb_pid", 0)),
                rgb_device_path=rgb_path,
                audio_alsa_device=_detect_astra_alsa_device(),
                laser_enabled=self.get_laser(),
                ldp_enabled=self.get_ldp(),
                ir_gain=self.get_ir_gain(),
                ir_exposure=self.get_ir_exposure(),
                registration_supported=dev.is_registration_supported(),
                extra={
                    "openni2_version": openni_ver,
                    "precision": self.precision.value,
                    "depth_resolution": [self.width, self.height],
                    "ir_resolution": [self.ir_width, self.ir_height],
                    "rgb_resolution": [self.rgb_width, self.rgb_height],
                    "ir_enabled": bool(self.enable_ir),
                    "ir_concurrent_supported": self._ir_concurrent_supported,
                    "stereo_baseline_mm": float(self.extrinsics.translation_mm[0]),
                },
            )

    def get_laser(self) -> bool | None:
        """Return current 850nm laser projector state (tracked if firmware is write-only)."""
        with self._lock:
            if self._device is None or not self._device.is_open:
                return None
            hw_val = self._device.get_property_int(oni.OBEXTENSION_ID_LASER_EN)
            if hw_val is None:
                hw_val = self._device.get_property_uint64(
                    oni.XN_MODULE_PROPERTY_EMITTER_STATE
                )
            if hw_val is None:
                hw_val = self._device.get_property_int(
                    oni.XN_MODULE_PROPERTY_EMITTER_STATE
                )
            if hw_val is not None:
                self._laser_state = bool(hw_val)
            return self._laser_state

    def set_laser(self, enabled: bool) -> bool:
        """Enable or disable the 850nm structured-light laser projector.

        On Orbbec MX400 firmware (e.g. 5.8.22 / RD108C-009), Automatic Power
        Control (``XN_MODULE_PROPERTY_APC_ENABLED``) automatically re-ignites
        the laser within ~60 ms if left enabled. Disabling APC alongside
        ``OBEXTENSION_ID_LASER_EN=0`` cleanly suppresses the laser, and
        re-enabling APC alongside ``OBEXTENSION_ID_LASER_EN=1`` restores it.
        On macOS ``structureio/OpenNI2`` (``libPS1080.dylib``), falls back to
        ``XN_MODULE_PROPERTY_EMITTER_STATE``.
        """
        with self._lock:
            dev = self._require_device()
            target = bool(enabled)
            val = 1 if target else 0
            dev.set_property_uint64(oni.XN_MODULE_PROPERTY_APC_ENABLED, val)
            ok = dev.set_property_int(oni.OBEXTENSION_ID_LASER_EN, val)
            if not ok:
                ok = dev.set_property_uint64(
                    oni.XN_MODULE_PROPERTY_EMITTER_STATE, val
                ) or dev.set_property_int(oni.XN_MODULE_PROPERTY_EMITTER_STATE, val)
            if ok:
                self._laser_state = target
            return ok

    def get_ldp(self) -> bool | None:
        """Query Laser Distance Protection (LDP) proximity safety enable state."""
        with self._lock:
            dev = self._require_device()
            val = dev.get_property_int(oni.OBEXTENSION_ID_LDP_EN)
            return None if val is None else bool(val)

    def set_ldp(self, enabled: bool) -> bool:
        """Set Laser Distance Protection (LDP) state (skips flash write if unchanged)."""
        with self._lock:
            dev = self._require_device()
            target = bool(enabled)
            cur = self.get_ldp()
            if cur is not None and cur == target:
                return True
            return dev.set_property_int(oni.OBEXTENSION_ID_LDP_EN, 1 if target else 0)

    def get_ir_gain(self) -> int | None:
        with self._lock:
            dev = self._require_device()
            val = dev.get_property_int(oni.OBEXTENSION_ID_IR_GAIN)
            if val is None and self._ir_stream is not None:
                val = _stream_get_property_int(
                    self._ir_stream, oni.ONI_STREAM_PROPERTY_GAIN
                )
            return val

    def set_ir_gain(self, gain: int, *, allow_unsafe: bool = False) -> bool:
        gain_i = int(gain)
        if not allow_unsafe and not (1 <= gain_i <= 127):
            raise ValueError(
                f"IR gain {gain_i} outside safe hardware range [1, 127] "
                "(pass allow_unsafe=True to override)"
            )
        with self._lock:
            dev = self._require_device()
            ok = dev.set_property_int(oni.OBEXTENSION_ID_IR_GAIN, gain_i)
            if not ok and self._ir_stream is not None:
                ok = _stream_set_property_int(
                    self._ir_stream, oni.ONI_STREAM_PROPERTY_GAIN, gain_i
                )
            return ok

    def get_ir_exposure(self) -> int | None:
        with self._lock:
            dev = self._require_device()
            val = dev.get_property_int(oni.OBEXTENSION_ID_IR_EXP)
            if val is None and self._ir_stream is not None:
                val = _stream_get_property_int(
                    self._ir_stream, oni.ONI_STREAM_PROPERTY_EXPOSURE
                )
            return val

    def set_ir_exposure(self, exposure: int) -> bool:
        exp_i = int(exposure)
        if not (0 <= exp_i <= 100000):
            raise ValueError(
                f"IR exposure {exp_i} outside valid hardware range [0, 100000]"
            )
        with self._lock:
            dev = self._require_device()
            ok = dev.set_property_int(oni.OBEXTENSION_ID_IR_EXP, exp_i)
            if not ok and self._ir_stream is not None:
                ok = _stream_set_property_int(
                    self._ir_stream, oni.ONI_STREAM_PROPERTY_EXPOSURE, exp_i
                )
            return ok

    # ------------------------------------------------------------------
    # Dynamic Stream Configuration
    # ------------------------------------------------------------------

    def set_precision(self, precision: DepthPrecision) -> None:
        """Dynamically switch depth stream precision between 100um and 1mm."""
        with self._lock:
            target = DepthPrecision(precision)
            self.precision = target
            if self._depth_stream is None:
                return

            was_started = self._depth_stream.is_started
            self._depth_stream.stop()
            self._depth_stream.set_video_mode(
                self.width,
                self.height,
                self.fps,
                _pixel_format_for_precision(target),
            )
            self._depth_intrinsics = self._depth_stream.get_intrinsics(
                self.width, self.height
            )
            if was_started:
                self._depth_stream.start()
                # Drain up to 2 transition frames so the caller immediately sees the new format.
                expected_fmt = _pixel_format_for_precision(target)
                for _ in range(3):
                    try:
                        _, _, _, fmt = self._depth_stream.read_frame_u16(timeout_ms=1000)
                        if fmt == expected_fmt:
                            break
                    except TimeoutError:
                        break

    def set_ir_enabled(self, enabled: bool) -> None:
        """Enable or disable 850nm IR capture (concurrently or time-multiplexed)."""
        with self._lock:
            target = bool(enabled)
            self.enable_ir = target
            if not self._running or self._device is None:
                return

            if target and self._ir_stream is None:
                self._start_ir_stream_locked()
            elif not target and self._ir_stream is not None:
                self._ir_stream.destroy()
                self._ir_stream = None

    def set_ir_resolution(
        self, width: int, height: int, fps: int = 30
    ) -> tuple[int, int]:
        """Dynamically switch 850nm IR stream resolution (e.g., 640x480 <-> 1280x1024)."""
        w, h, f = int(width), int(height), int(fps)
        if w <= 0 or h <= 0 or f <= 0:
            raise ValueError(f"IR resolution/fps must be positive, got {w}x{h}@{f}")
        with self._lock:
            self.ir_width, self.ir_height, self.ir_fps = w, h, f
            if self._ir_stream is not None:
                try:
                    self._ir_stream.stop()
                except Exception:
                    pass
                try:
                    self._ir_stream.destroy()
                finally:
                    self._ir_stream = None
                if self._device is not None and self._device.is_open:
                    self._start_ir_stream_locked()
                    if self._ir_stream is not None and self._ir_stream.is_started:
                        try:
                            self._ir_stream.read_frame_u16(timeout_ms=1000)
                        except (TimeoutError, oni.OpenNI2Error):
                            pass
            return (self.ir_width, self.ir_height)

    # ------------------------------------------------------------------
    # Frame Capture
    # ------------------------------------------------------------------

    def _read_depth_locked(self, timeout_ms: int) -> DepthFrame:
        if self._depth_stream is None or not self._depth_stream.is_started:
            raise RuntimeError("Depth stream is not active")

        raw_u16, dev_ts_us, frame_idx, pix_fmt = self._depth_stream.read_frame_u16(
            timeout_ms=timeout_ms
        )
        host_ts_ns = time.monotonic_ns()

        if pix_fmt == oni.ONI_PIXEL_FORMAT_DEPTH_100_UM:
            eff_precision = DepthPrecision.UM_100
            depth_mm = raw_u16.astype(np.float32) * np.float32(0.1)
        elif pix_fmt == oni.ONI_PIXEL_FORMAT_DEPTH_1_MM:
            eff_precision = DepthPrecision.MM_1
            depth_mm = raw_u16.astype(np.float32)
        else:
            eff_precision = self.precision
            scale = np.float32(0.1) if eff_precision == DepthPrecision.UM_100 else np.float32(1.0)
            depth_mm = raw_u16.astype(np.float32) * scale

        h, w = raw_u16.shape
        intr = (
            self._depth_intrinsics
            if (self._depth_intrinsics.width == w and self._depth_intrinsics.height == h)
            else self._depth_intrinsics.scaled(w, h)
        )
        return DepthFrame(
            raw=raw_u16,
            depth_mm=depth_mm,
            precision=eff_precision,
            timestamp_ns=host_ts_ns,
            device_timestamp_us=dev_ts_us,
            frame_index=frame_idx,
            intrinsics=intr,
        )

    def _read_ir_from_stream_locked(
        self, stream: oni.OpenNI2Stream, timeout_ms: int
    ) -> IRFrame:
        if self._laser_state is False and self._device is not None:
            # Keep firmware watchdog from re-enabling the laser during passive IR streaming.
            self._device.set_property_int(oni.OBEXTENSION_ID_LASER_EN, 0)

        ir_u16, dev_ts_us, frame_idx, _ = stream.read_frame_u16(timeout_ms=timeout_ms)
        host_ts_ns = time.monotonic_ns()
        return IRFrame(
            ir_u16=ir_u16,
            laser_enabled=self._laser_state,
            timestamp_ns=host_ts_ns,
            device_timestamp_us=dev_ts_us,
            frame_index=frame_idx,
        )

    def _read_ir_ephemeral_locked(self, timeout_ms: int) -> IRFrame:
        """Read one IR frame when no persistent IR stream is running.

        Tries concurrent IR start first; if unsupported by firmware, transparently
        pauses Depth -> reads IR -> restores Depth.
        """
        dev = self._require_device()
        paused_depth = False
        temp_ir = dev.create_stream(oni.ONI_SENSOR_IR)
        try:
            self._configure_ir_stream_locked(temp_ir)
            try:
                temp_ir.start()
            except oni.OpenNI2Error:
                if self._depth_stream is not None and self._depth_stream.is_started:
                    self._depth_stream.stop()
                    paused_depth = True
                    self._ir_concurrent_supported = False
                    temp_ir.start()
                else:
                    raise
            return self._read_ir_from_stream_locked(temp_ir, timeout_ms)
        finally:
            temp_ir.destroy()
            if paused_depth and self._depth_stream is not None:
                self._depth_stream.start()

    def read_ir_frame(self, timeout_ms: int = 1500) -> IRFrame:
        """Capture a single 16-bit 850nm IR frame."""
        with self._lock:
            if not self._running:
                raise RuntimeError("AstraProCamera is not started")
            if self._ir_stream is not None and self._ir_stream.is_started:
                return self._read_ir_from_stream_locked(self._ir_stream, timeout_ms)
            return self._read_ir_ephemeral_locked(timeout_ms)

    def read_synced(self, timeout_ms: int = 1500) -> SyncedFrameBundle:
        """Capture a synchronized Depth + RGB (+ optional IR) frame bundle."""
        with self._lock:
            if not self._running:
                raise RuntimeError("AstraProCamera is not started")

            depth = self._read_depth_locked(timeout_ms=timeout_ms)

            rgb: RGBFrame | None = None
            skew_ms: float | None = None
            if self.enable_rgb and self._uvc is not None:
                rgb = self._uvc.get_latest(timeout_ms=timeout_ms, copy=True)
                if rgb is not None:
                    skew_ms = (rgb.timestamp_ns - depth.timestamp_ns) / 1e6

            ir: IRFrame | None = None
            if self.enable_ir:
                if self._ir_stream is not None and self._ir_stream.is_started:
                    ir = self._read_ir_from_stream_locked(self._ir_stream, timeout_ms)
                else:
                    ir = self._read_ir_ephemeral_locked(timeout_ms)

            return SyncedFrameBundle(
                depth=depth,
                rgb=rgb,
                ir=ir,
                rgb_depth_skew_ms=skew_ms,
            )

    def capture_active_vs_passive_ir(
        self, settle_frames: int = 8
    ) -> tuple[IRFrame, IRFrame]:
        """Capture an Active 850nm Speckle IR frame and a Passive 850nm NIR frame.

        1. Captures Active 850nm Speckle IR with laser ON (``laser_enabled=True``).
        2. Disables APC + laser (``laser_enabled=False``), discards ``settle_frames``
           frames (maintaining laser suppression across MX400 watchdog intervals
           and ensuring >= 150 ms settle time), and captures Passive 850nm NIR.
        3. Restores original laser state and Depth stream cleanly in ``finally:``.
        """
        with self._lock:
            dev = self._require_device()
            prev_laser = True if self._laser_state is None else self._laser_state
            had_ir = self._ir_stream is not None and self._ir_stream.is_started
            paused_depth = False
            stream = self._ir_stream

            if not had_ir:
                stream = dev.create_stream(oni.ONI_SENSOR_IR)
                try:
                    self._configure_ir_stream_locked(stream)
                    try:
                        stream.start()
                    except oni.OpenNI2Error:
                        if self._depth_stream is not None and self._depth_stream.is_started:
                            self._depth_stream.stop()
                            paused_depth = True
                            self._ir_concurrent_supported = False
                            stream.start()
                        else:
                            raise
                except Exception:
                    stream.destroy()
                    if paused_depth and self._depth_stream is not None:
                        self._depth_stream.start()
                    raise

            assert stream is not None
            try:
                # --- Step 1: Active 850nm Laser Speckle IR ---
                self.set_laser(True)
                warmup = 4 if not prev_laser else 2
                for _ in range(warmup):
                    stream.read_frame_u16(timeout_ms=1500)
                act_u16, act_ts_us, act_idx, _ = stream.read_frame_u16(timeout_ms=1500)
                active_ir = IRFrame(
                    ir_u16=act_u16,
                    laser_enabled=True,
                    timestamp_ns=time.monotonic_ns(),
                    device_timestamp_us=act_ts_us,
                    frame_index=act_idx,
                )

                # --- Step 2: Passive 850nm NIR (Laser OFF) ---
                self.set_laser(False)
                t_off_start = time.monotonic()
                n_settle = max(6, int(settle_frames))
                discarded = 0
                # Pump frames while re-asserting LASER_EN=0 every 2 frames so the
                # MX400 firmware watchdog (~250ms) never re-ignites the laser mid-settle,
                # and wait until both settle_frames AND >= 150ms have elapsed.
                while discarded < n_settle or (time.monotonic() - t_off_start) < 0.15:
                    if discarded % 2 == 0:
                        dev.set_property_int(oni.OBEXTENSION_ID_LASER_EN, 0)
                    stream.read_frame_u16(timeout_ms=1500)
                    discarded += 1
                    if discarded > n_settle + 20:
                        break

                dev.set_property_int(oni.OBEXTENSION_ID_LASER_EN, 0)
                pas_u16, pas_ts_us, pas_idx, _ = stream.read_frame_u16(timeout_ms=1500)
                passive_ir = IRFrame(
                    ir_u16=pas_u16,
                    laser_enabled=False,
                    timestamp_ns=time.monotonic_ns(),
                    device_timestamp_us=pas_ts_us,
                    frame_index=pas_idx,
                )

                return active_ir, passive_ir
            finally:
                # --- Step 3: Restore original laser state & streams ---
                try:
                    self.set_laser(prev_laser)
                    if prev_laser:
                        # Allow projector to re-ignite before resuming Depth reads.
                        time.sleep(0.08)
                        for _ in range(3):
                            try:
                                stream.read_frame_u16(timeout_ms=500)
                            except Exception:
                                break
                finally:
                    if not had_ir:
                        stream.destroy()
                    if paused_depth and self._depth_stream is not None:
                        self._depth_stream.start()
