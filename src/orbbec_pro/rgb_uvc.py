"""Cross-platform UVC RGB driver for Orbbec Astra Pro HD Camera (2bc5:0501).

Handles V4L2 discovery on Linux (with MJPG compression to preserve USB 2.0
bandwidth for concurrent Depth streaming), AVFoundation discovery on macOS,
background daemon capture keeping the latest RGBFrame, and V4L2 camera controls.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from orbbec_pro.types import DEFAULT_RGB_INTRINSICS_640X480, RGBFrame

ORBBEC_USB_VID = "2bc5"
ORBBEC_RGB_PID = "0501"

_CTRL_LINE_RE = re.compile(r"^\s*([a-zA-Z0-9_]+)\s+0x[0-9a-fA-F]+\s+\([^)]+\)\s*:.*\bvalue=(-?\d+)")
_SAFE_CTRL_NAME_RE = re.compile(r"^[a-zA-Z0-9_]+$")


def _read_text_quiet(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return None


def _matches_orbbec_usb_sysfs(video_sys_dir: Path) -> bool:
    """Walk up /sys/class/video4linux/videoX/device parents for 2bc5:0501."""
    device_link = video_sys_dir / "device"
    if not device_link.exists():
        return False
    cur = device_link.resolve()
    for _ in range(6):
        vid = _read_text_quiet(cur / "idVendor")
        pid = _read_text_quiet(cur / "idProduct")
        if vid is not None and pid is not None:
            return vid.lower() == ORBBEC_USB_VID and pid.lower() == ORBBEC_RGB_PID
        if cur.parent == cur:
            break
        cur = cur.parent
    return False


def _discover_macos_avfoundation_index() -> int | None:
    """Locate Astra Pro HD Camera index on macOS via system_profiler or probing."""
    try:
        proc = subprocess.run(
            ["system_profiler", "SPCameraDataType", "-json"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            payload = json.loads(proc.stdout)
            cameras = payload.get("SPCameraDataType", [])
            for idx, cam in enumerate(cameras):
                name = str(cam.get("_name", "")).lower()
                model_id = str(cam.get("spcamera_model-id", "")).lower()
                if (
                    "astra pro" in name
                    or "orbbec" in name
                    or ("2bc5" in model_id and "0501" in model_id)
                ):
                    return idx
    except (OSError, subprocess.SubprocessError, ValueError):
        pass

    # Fallback: probe first few AVFoundation camera indices
    for idx in range(4):
        cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
        try:
            if cap.isOpened():
                return idx
        finally:
            cap.release()
    return None


def discover_orbbec_uvc_device() -> str | int | None:
    """Discover the Orbbec Astra Pro UVC RGB camera (2bc5:0501).

    Returns:
        Linux: device path string (e.g. ``"/dev/orbbec-rgb-0"`` or ``"/dev/video0"``).
        macOS: AVFoundation camera index ``int``.
        ``None`` if no matching device is found.
    """
    if sys.platform.startswith("linux"):
        udev_link = Path("/dev/orbbec-rgb-0")
        if udev_link.exists():
            return str(udev_link)

        v4l_root = Path("/sys/class/video4linux")
        if v4l_root.is_dir():
            video_dirs = sorted(
                v4l_root.glob("video*"),
                key=lambda p: (
                    int(p.name[5:]) if p.name[5:].isdigit() else 9999,
                    p.name,
                ),
            )
            for vdir in video_dirs:
                # Skip UVC metadata nodes (index == "1"); capture node has index == "0".
                idx_str = _read_text_quiet(vdir / "index")
                if idx_str != "0":
                    continue
                if _matches_orbbec_usb_sysfs(vdir):
                    dev_path = Path("/dev") / vdir.name
                    if dev_path.exists():
                        return str(dev_path)
        return None

    if sys.platform == "darwin":
        return _discover_macos_avfoundation_index()

    return None


class OrbbecUVCCamera:
    """Threaded UVC RGB camera capture for Orbbec Astra Pro HD Camera."""

    def __init__(
        self,
        device: str | int | None = None,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
    ) -> None:
        self._requested_device = device
        self._resolved_device: str | int | None = device
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)

        self._cap: cv2.VideoCapture | None = None
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._frame_event = threading.Event()
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._latest: RGBFrame | None = None
        self._frame_index = 0
        self._first_frame_pending = True
        self._last_consumer_ns = 0
        self._idle_threshold_ns = 1_500_000_000
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def device_path(self) -> str | None:
        if self._resolved_device is None:
            self._resolved_device = discover_orbbec_uvc_device()
        if self._resolved_device is None:
            return None
        if isinstance(self._resolved_device, str):
            return self._resolved_device
        return f"avfoundation:{self._resolved_device}"

    def start(self) -> None:
        """Open the UVC device, configure MJPG + resolution, and start background capture."""
        if self._running:
            return

        dev = (
            self._requested_device
            if self._requested_device is not None
            else discover_orbbec_uvc_device()
        )
        if dev is None:
            raise RuntimeError(
                "Orbbec Astra Pro UVC RGB camera (2bc5:0501) not found."
            )
        self._resolved_device = dev

        if sys.platform.startswith("linux"):
            cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        elif sys.platform == "darwin":
            cap = cv2.VideoCapture(dev, cv2.CAP_AVFOUNDATION)
        else:
            cap = cv2.VideoCapture(dev)

        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open Orbbec UVC RGB device: {dev!r}")

        # Request MJPG BEFORE width/height/fps on Linux so USB 2.0 bandwidth stays low
        # and does not starve concurrent OpenNI2 Depth/IR streaming on the same root hub.
        if sys.platform.startswith("linux"):
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)

        self._cap = cap
        self._latest = None
        self._frame_index = 0
        self._first_frame_pending = True
        self._last_consumer_ns = 0
        self._frame_event.clear()
        self._wake_event.clear()
        self._stop_event.clear()
        self._running = True

        self._thread = threading.Thread(
            target=self._capture_loop,
            name="orbbec-uvc-capture",
            daemon=True,
        )
        self._thread.start()

    def _capture_loop(self) -> None:
        consecutive_failures = 0
        while not self._stop_event.is_set():
            cap = self._cap
            if cap is None:
                break
            grabbed = cap.grab()
            ts_ns = time.monotonic_ns()
            if not grabbed:
                consecutive_failures += 1
                if consecutive_failures > 50:
                    time.sleep(0.02)
                else:
                    time.sleep(0.005)
                continue

            consecutive_failures = 0
            should_decode = (
                self._first_frame_pending
                or self._wake_event.is_set()
                or (ts_ns - self._last_consumer_ns) <= self._idle_threshold_ns
            )
            if not should_decode:
                continue

            ok, frame = cap.retrieve()
            if not ok or frame is None or frame.size == 0:
                continue

            h, w = frame.shape[:2]
            intr = DEFAULT_RGB_INTRINSICS_640X480.scaled_square_pixels(w, h)
            with self._cond:
                self._frame_index += 1
                self._latest = RGBFrame(
                    bgr=np.ascontiguousarray(frame, dtype=np.uint8),
                    timestamp_ns=ts_ns,
                    frame_index=self._frame_index,
                    intrinsics=intr,
                )
                self._first_frame_pending = False
                self._wake_event.clear()
                self._cond.notify_all()
            self._frame_event.set()

    def get_latest(self, timeout_ms: int = 1500, copy: bool = True) -> RGBFrame | None:
        """Return the latest captured RGBFrame, waking lazy MJPG decode if camera was idle."""
        now = time.monotonic_ns()
        with self._cond:
            prev_consumer_ns = self._last_consumer_ns
            self._last_consumer_ns = now
            was_idle = (
                self._running
                and not self._first_frame_pending
                and (prev_consumer_ns == 0 or (now - prev_consumer_ns) > self._idle_threshold_ns)
            )
            prev_idx = self._frame_index

        if was_idle and timeout_ms > 0:
            self._wake_event.set()
            wait_s = min(timeout_ms, 120) / 1000.0
            deadline = time.monotonic() + wait_s
            with self._cond:
                while self._frame_index == prev_idx and self._running:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        break
                    self._cond.wait(timeout=remaining)
        elif not self._frame_event.is_set() and timeout_ms > 0:
            self._frame_event.wait(timeout=timeout_ms / 1000.0)

        with self._cond:
            frame = self._latest
            if frame is None:
                return None
            if not copy:
                return frame
            return RGBFrame(
                bgr=frame.bgr.copy(),
                timestamp_ns=frame.timestamp_ns,
                frame_index=frame.frame_index,
                intrinsics=frame.intrinsics,
            )

    def read_frame(self, timeout_ms: int = 1500) -> RGBFrame:
        """Return the latest RGBFrame or raise TimeoutError."""
        frame = self.get_latest(timeout_ms=timeout_ms, copy=True)
        if frame is None:
            raise TimeoutError(
                f"Timed out after {timeout_ms} ms waiting for Orbbec UVC RGB frame"
            )
        return frame

    def get_v4l2_controls(self) -> dict[str, int]:
        """Query current V4L2 camera controls on Linux; returns empty dict on macOS."""
        if not sys.platform.startswith("linux"):
            return {}
        dev = self.device_path
        if not dev or not dev.startswith("/dev/"):
            return {}
        try:
            proc = subprocess.run(
                ["v4l2-ctl", "-d", dev, "--list-ctrls"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return {}
        if proc.returncode != 0:
            return {}

        controls: dict[str, int] = {}
        for line in proc.stdout.splitlines():
            m = _CTRL_LINE_RE.match(line)
            if m:
                controls[m.group(1)] = int(m.group(2))
        return controls

    def set_v4l2_control(self, name: str, value: int) -> bool:
        """Set a V4L2 control by name on Linux; graceful False on macOS."""
        if not sys.platform.startswith("linux"):
            return False
        if not _SAFE_CTRL_NAME_RE.match(name):
            return False
        dev = self.device_path
        if not dev or not dev.startswith("/dev/"):
            return False
        try:
            proc = subprocess.run(
                ["v4l2-ctl", "-d", dev, f"--set-ctrl={name}={int(value)}"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            return proc.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def stop(self) -> None:
        """Stop the background capture thread and release the V4L2/AVFoundation device."""
        self._stop_event.set()
        self._wake_event.clear()
        with self._cond:
            self._running = False
            self._cond.notify_all()

        thread = self._thread
        self._thread = None
        thread_stopped = True
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
            thread_stopped = not thread.is_alive()

        cap = self._cap
        self._cap = None
        if cap is not None and thread_stopped:
            cap.release()

        self._frame_event.clear()

    def __enter__(self) -> OrbbecUVCCamera:
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
