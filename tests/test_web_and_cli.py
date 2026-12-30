"""Hardware-free tests for the FastAPI 3D Web Studio and unified CLI."""

from __future__ import annotations

import base64
import importlib.util
import json
import sys
import types
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from orbbec_pro.cli import _render_ascii_doa, build_parser, main
from orbbec_pro.types import (
    BodyPose3D,
    DEFAULT_DEPTH_INTRINSICS_640X480,
    DEFAULT_RGB_INTRINSICS_640X480,
    DepthFrame,
    DepthPrecision,
    DeviceTelemetry,
    IRFrame,
    Joint3D,
    LivenessVerdict,
    PointCloudData,
    RGBFrame,
    SoundDOA,
    SyncedFrameBundle,
)
from orbbec_pro.web_studio import _high_speed_depth_burst, create_studio_app


def _make_synthetic_bundle(
    width: int = 160,
    height: int = 120,
    precision: DepthPrecision = DepthPrecision.UM_100,
    frame_index: int = 1,
    include_ir: bool = True,
) -> SyncedFrameBundle:
    """Build a small deterministic synthetic SyncedFrameBundle."""
    yy, xx = np.mgrid[0:height, 0:width]
    depth_mm = (1000.0 + 180.0 * np.sin(xx / 20.0) + 120.0 * np.cos(yy / 18.0)).astype(np.float32)
    # Place a small invalid patch to verify valid_ratio handling
    depth_mm[0:10, 0:10] = 0.0
    scale = 10.0 if precision == DepthPrecision.UM_100 else 1.0
    raw = np.round(depth_mm * scale).astype(np.uint16)

    d_intr = DEFAULT_DEPTH_INTRINSICS_640X480.scaled(width, height)
    r_intr = DEFAULT_RGB_INTRINSICS_640X480.scaled(width, height)

    depth = DepthFrame(
        raw=raw,
        depth_mm=depth_mm,
        precision=precision,
        timestamp_ns=1_000_000_000 + frame_index * 33_333_333,
        device_timestamp_us=1_000_000 + frame_index * 33_333,
        frame_index=frame_index,
        intrinsics=d_intr,
    )

    rgb_bgr = np.zeros((height, width, 3), dtype=np.uint8)
    rgb_bgr[..., 0] = (xx * 255 // max(1, width - 1)).astype(np.uint8)
    rgb_bgr[..., 1] = (yy * 255 // max(1, height - 1)).astype(np.uint8)
    rgb_bgr[..., 2] = 140
    rgb = RGBFrame(
        bgr=rgb_bgr,
        timestamp_ns=depth.timestamp_ns + 2_500_000,
        frame_index=frame_index,
        intrinsics=r_intr,
    )

    ir = None
    if include_ir:
        rng = np.random.default_rng(42 + frame_index)
        ir_u16 = rng.integers(80, 900, size=(height, width), dtype=np.uint16)
        ir = IRFrame(
            ir_u16=ir_u16,
            laser_enabled=True,
            timestamp_ns=depth.timestamp_ns,
            device_timestamp_us=depth.device_timestamp_us,
            frame_index=frame_index,
        )

    return SyncedFrameBundle(depth=depth, rgb=rgb, ir=ir, rgb_depth_skew_ms=2.5)


class FakeAstraProCamera:
    """In-memory mock matching the locked AstraProCamera interface."""

    def __init__(self) -> None:
        self._running = False
        self.precision = DepthPrecision.UM_100
        self.laser = True
        self.ldp = True
        self.ir_enabled = True
        self.ir_resolution = (1280, 1024)
        self.ir_fps = 30
        self.ir_gain = 96
        self.ir_exposure = 1049
        self.frame_idx = 0

    def start(self) -> None:
        self._running = True

    def stop(self) -> None:
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    def __enter__(self) -> FakeAstraProCamera:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    def get_telemetry(self) -> DeviceTelemetry:
        return DeviceTelemetry(
            uri="mock://astra-pro/0",
            vendor="ORBBEC",
            name="Astra Pro (Fake)",
            serial_number="FAKE-SN-0001",
            firmware_version="5.8.22-mock",
            usb_vid=0x2BC5,
            usb_pid=0x0403,
            rgb_device_path="/dev/video99",
            audio_alsa_device="hw:99,0",
            laser_enabled=self.laser,
            ldp_enabled=self.ldp,
            ir_gain=self.ir_gain,
            ir_exposure=self.ir_exposure,
            registration_supported=False,
            extra={
                "precision": self.precision.value,
                "ir_resolution": [self.ir_resolution[0], self.ir_resolution[1]],
            },
        )

    def read_synced(self, timeout_ms: int = 1500) -> SyncedFrameBundle:
        self.frame_idx += 1
        return _make_synthetic_bundle(
            precision=self.precision,
            frame_index=self.frame_idx,
            include_ir=self.ir_enabled,
        )

    def read_ir_frame(self, timeout_ms: int = 1500) -> IRFrame:
        return _make_synthetic_bundle(include_ir=True).ir  # type: ignore[return-value]

    def set_precision(self, precision: DepthPrecision) -> None:
        self.precision = precision

    def set_ir_enabled(self, enabled: bool) -> None:
        self.ir_enabled = enabled

    def set_ir_resolution(self, width: int, height: int, fps: int = 30) -> tuple[int, int]:
        self.ir_resolution = (int(width), int(height))
        self.ir_fps = int(fps)
        return self.ir_resolution

    def set_laser(self, enabled: bool) -> bool:
        self.laser = enabled
        return True

    def get_laser(self) -> bool | None:
        return self.laser

    def set_ldp(self, enabled: bool) -> bool:
        self.ldp = enabled
        return True

    def get_ldp(self) -> bool | None:
        return self.ldp

    def set_ir_gain(self, gain: int) -> bool:
        self.ir_gain = int(gain)
        return True

    def get_ir_gain(self) -> int | None:
        return self.ir_gain

    def set_ir_exposure(self, exposure: int) -> bool:
        self.ir_exposure = int(exposure)
        return True

    def get_ir_exposure(self) -> int | None:
        return self.ir_exposure

    def capture_active_vs_passive_ir(self, settle_frames: int = 8) -> tuple[IRFrame, IRFrame]:
        rng = np.random.default_rng(7)
        # Active frame has strong high-frequency speckle
        active_img = rng.integers(50, 1020, size=(120, 160), dtype=np.uint16)
        # Passive frame is smooth low-variance NIR
        passive_img = np.full((120, 160), 120, dtype=np.uint16)
        active = IRFrame(
            ir_u16=active_img,
            laser_enabled=True,
            timestamp_ns=1_000,
            device_timestamp_us=10,
            frame_index=10,
        )
        passive = IRFrame(
            ir_u16=passive_img,
            laser_enabled=False,
            timestamp_ns=2_000,
            device_timestamp_us=20,
            frame_index=18,
        )
        return active, passive


def _install_pointcloud_stub_if_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install a minimal pure-numpy pointcloud stub only if the real sibling module is absent."""
    if importlib.util.find_spec("orbbec_pro.pointcloud") is not None:
        return

    mod = types.ModuleType("orbbec_pro.pointcloud")

    def depth_to_pointcloud(
        depth: DepthFrame,
        rgb: RGBFrame | None = None,
        extrinsics: Any = None,
        stride: int = 1,
        min_depth_mm: float = 250.0,
        max_depth_mm: float = 6000.0,
    ) -> PointCloudData:
        z = depth.depth_mm[::stride, ::stride]
        h, w = z.shape
        yy, xx = np.mgrid[0:h, 0:w]
        valid = (z >= min_depth_mm) & (z <= max_depth_mm)
        zv = z[valid].astype(np.float32)
        xv = ((xx[valid] * stride - depth.intrinsics.cx) * zv / depth.intrinsics.fx).astype(np.float32)
        yv = ((yy[valid] * stride - depth.intrinsics.cy) * zv / depth.intrinsics.fy).astype(np.float32)
        pts = np.stack([xv, yv, zv], axis=-1) if zv.size else np.empty((0, 3), dtype=np.float32)
        cols = None
        if rgb is not None and zv.size:
            sub = rgb.bgr[::stride, ::stride][valid]
            cols = sub[:, ::-1].copy().astype(np.uint8)
        return PointCloudData(points_xyz_mm=pts, colors_rgb=cols)

    def colorize_depth(depth: DepthFrame, min_mm: float = 400.0, max_mm: float = 4000.0) -> np.ndarray:
        norm = np.clip((depth.depth_mm - min_mm) / max(1.0, max_mm - min_mm), 0.0, 1.0)
        u8 = (norm * 255.0).astype(np.uint8)
        return np.stack([u8, 255 - u8, u8 // 2], axis=-1)

    def normalize_ir_u8(ir: IRFrame, clahe: bool = True) -> np.ndarray:
        arr = ir.ir_u16
        lo, hi = float(np.min(arr)), float(np.max(arr))
        if hi <= lo:
            return np.zeros(arr.shape, dtype=np.uint8)
        return np.clip((arr.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)

    mod.depth_to_pointcloud = depth_to_pointcloud  # type: ignore[attr-defined]
    mod.colorize_depth = colorize_depth  # type: ignore[attr-defined]
    mod.normalize_ir_u8 = normalize_ir_u8  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "orbbec_pro.pointcloud", mod)


@pytest.fixture()
def fake_audio_module(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {"gain_db": None}
    mod = types.ModuleType("orbbec_pro.audio_array")

    def set_mic_gain_db(gain_db: float) -> float:
        state["gain_db"] = float(gain_db)
        return float(gain_db)

    def discover_astra_audio_device() -> str:
        return "hw:99,0"

    def capture_audio_chunk(duration_s: float) -> dict[str, Any]:
        return {"duration_s": duration_s}

    def estimate_sound_doa(_chunk: Any) -> SoundDOA:
        return SoundDOA(
            azimuth_deg=-15.5,
            tdoa_us=-42.1,
            confidence=0.87,
            rms_left_dbfs=-22.3,
            rms_right_dbfs=-25.1,
            peak_dbfs=-9.4,
            dominant_freq_hz=880.0,
        )

    mod.set_mic_gain_db = set_mic_gain_db  # type: ignore[attr-defined]
    mod.discover_astra_audio_device = discover_astra_audio_device  # type: ignore[attr-defined]
    mod.capture_audio_chunk = capture_audio_chunk  # type: ignore[attr-defined]
    mod.estimate_sound_doa = estimate_sound_doa  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "orbbec_pro.audio_array", mod)
    return state


@pytest.fixture()
def fake_perception_module(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = types.ModuleType("orbbec_pro.perception_3d")

    class FakeFaceLivenessEngine3D:
        def evaluate(self, bundle: SyncedFrameBundle, extrinsics: Any = None) -> LivenessVerdict:
            return LivenessVerdict(
                is_live_3d_face=True,
                face_detected=True,
                confidence=0.94,
                reject_reasons=[],
                face_bbox_xywh=(20, 15, 60, 75),
                nose_tip_depth_mm=650.2,
                nose_to_cheek_relief_mm=24.8,
                plane_fit_rms_residual_mm=9.5,
                valid_depth_coverage=0.96,
                ir_skin_reflectance_ok=True,
            )

        def annotate(self, bundle: SyncedFrameBundle, verdict: LivenessVerdict) -> np.ndarray:
            return bundle.rgb.bgr.copy() if bundle.rgb is not None else np.zeros((120, 160, 3), dtype=np.uint8)

    class FakeBodyGestureTracker3D:
        def process(self, bundle: SyncedFrameBundle, extrinsics: Any = None) -> BodyPose3D:
            return BodyPose3D(
                joints={
                    "left_shoulder": Joint3D("left_shoulder", 60.0, 40.0, -150.0, -80.0, 1200.0, 0.99, True),
                    "right_shoulder": Joint3D("right_shoulder", 100.0, 40.0, 150.0, -80.0, 1200.0, 0.98, True),
                },
                torso_distance_mm=1200.0,
                joint_angles_deg={"left_elbow_deg": 145.0},
                active_gestures=["hand_raised"],
                timestamp_ns=bundle.depth.timestamp_ns,
            )

        def annotate(self, bundle: SyncedFrameBundle, pose: BodyPose3D) -> np.ndarray:
            return bundle.rgb.bgr.copy() if bundle.rgb is not None else np.zeros((120, 160, 3), dtype=np.uint8)

    mod.FaceLivenessEngine3D = FakeFaceLivenessEngine3D  # type: ignore[attr-defined]
    mod.BodyGestureTracker3D = FakeBodyGestureTracker3D  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "orbbec_pro.perception_3d", mod)


def test_studio_index_and_telemetry() -> None:
    cam = FakeAstraProCamera()
    app = create_studio_app(camera=cam, manage_camera_lifecycle=True)
    assert app.version == "0.3.4"
    with TestClient(app) as client:
        assert cam.is_running is True

        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "ORBBEC ASTRA PRO" in r_home.text
        assert "/static/vendor/three.module.min.js" in r_home.text
        assert "/static/vendor/OrbitControls.js" in r_home.text
        assert "unpkg.com" not in r_home.text
        assert "FallbackCanvas2DRenderer" in r_home.text
        assert "/ws/stream" in r_home.text
        # Verify proper SO(3) OpenCV-to-WebGL coordinate mapping (no left-right mirroring)
        assert "posBuf[j + 1] = -xyz[j + 1];" in r_home.text
        assert "posBuf[j + 2] = -xyz[j + 2];" in r_home.text
        assert "controls.target.set(0, 0, -1200);" in r_home.text
        assert 'id="lang-mode"' in r_home.text
        assert "EN·中" in r_home.text
        assert "orbbec_lang_mode" in r_home.text
        assert 'id="pro-tooltip"' in r_home.text
        assert 'id="btn-glossary"' in r_home.text
        assert 'id="glossary-modal"' in r_home.text
        assert 'id="glossary-search"' in r_home.text
        assert '<span id="glossary-count" class="glossary-count">44 terms</span>' in r_home.text
        assert "~130ms" in r_home.text
        assert "~250ms" not in r_home.text
        assert 'id="sl-ir-gain" type="range" min="16" max="127" step="1" value="96"' in r_home.text
        assert 'id="val-ir-gain" class="val">96</span>' in r_home.text
        assert 'id="btn-run-safety"' in r_home.text
        assert 'id="btn-run-hdr"' in r_home.text
        assert 'id="btn-run-metrology"' in r_home.text
        assert 'id="lim-deepwater-card"' in r_home.text
        for tip_key in (
            "fps", "pts", "ctr", "valid", "skew", "mode",
            "density", "denoise", "colormode", "ptsize",
            "vp_rgb", "vp_depth", "vp_ir", "vp_doa",
            "laser", "ldp", "precision", "irstream", "irres", "irmode",
            "irgain", "irexp", "micgain",
            "ircompare", "liveness", "body3d", "telemetry",
            "tab_studio", "tab_embodied", "tab_optics", "tab_limits",
            "emb_grasp", "emb_nav", "emb_vla", "emb_safety",
            "opt_mesh", "opt_vibro", "opt_material", "opt_hdr", "opt_metrology",
            "lim_tri", "lim_usb", "lim_sigma", "lim_deepwater",
        ):
            assert f'data-tip="{tip_key}"' in r_home.text, f"Missing data-tip={tip_key}"
        assert 'id="workbench-tabs"' in r_home.text
        assert 'id="panel-studio"' in r_home.text
        assert 'id="panel-embodied"' in r_home.text
        assert 'id="panel-optics"' in r_home.text
        assert 'id="panel-limits"' in r_home.text
        assert 'id="sel-ir-res"' in r_home.text
        assert '<option value="1280x1024" selected>1280×1024 SXGA 1.3MP (7.4 FPS Ultra-HD)</option>' in r_home.text
        assert '1280×1024 SXGA 1.3MP (7.4 FPS Ultra-HD)' in r_home.text
        assert 'id="sel-ir-mode"' in r_home.text
        assert 'id="ir-res-badge"' in r_home.text
        assert "1280x1024" in r_home.text
        assert "ir_mode=" in r_home.text

        # Offline vendored Three.js ES modules must be served locally with HTTP 200
        r_three = client.get("/static/vendor/three.module.min.js")
        assert r_three.status_code == 200
        assert "javascript" in r_three.headers.get("content-type", "")
        assert len(r_three.content) > 100_000

        r_orbit = client.get("/static/vendor/OrbitControls.js")
        assert r_orbit.status_code == 200
        assert "javascript" in r_orbit.headers.get("content-type", "")
        assert "./three.module.min.js" in r_orbit.text

        r_tel = client.get("/api/telemetry")
        assert r_tel.status_code == 200
        tel = r_tel.json()
        assert tel["serial_number"] == "FAKE-SN-0001"
        assert tel["usb_vid"] == 0x2BC5
        assert tel["laser_enabled"] is True
        assert tel["extra"]["ir_enabled"] is True
        assert tel["extra"]["precision"] == "100um"

    assert cam.is_running is False


def test_studio_control_endpoint(fake_audio_module: dict[str, Any]) -> None:
    cam = FakeAstraProCamera()
    app = create_studio_app(camera=cam, manage_camera_lifecycle=True)
    with TestClient(app) as client:
        res = client.post(
            "/api/control",
            json={
                "laser": False,
                "ldp": False,
                "precision": "1mm",
                "ir_enabled": False,
                "ir_resolution": "1280x1024",
                "ir_gain": 112,
                "ir_exposure": 2500,
                "mic_gain_db": 32.5,
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["ok"] is True
        assert cam.laser is False
        assert cam.ldp is False
        assert cam.precision == DepthPrecision.MM_1
        assert cam.ir_enabled is False
        assert cam.ir_resolution == (1280, 1024)
        assert cam.ir_fps == 30
        assert body["applied"]["ir_resolution"] == [1280, 1024]
        assert body["telemetry"]["extra"]["ir_resolution"] == [1280, 1024]
        assert cam.ir_gain == 112
        assert cam.ir_exposure == 2500
        assert fake_audio_module["gain_db"] == 32.5
        assert body["telemetry"]["laser_enabled"] is False
        assert body["telemetry"]["ir_gain"] == 112

        # 7-bit CMOS PGA register protection: ir_gain >= 128 must be rejected with 422
        res_blackout = client.post("/api/control", json={"ir_gain": 192})
        assert res_blackout.status_code == 422
        assert cam.ir_gain == 112
        res_wrap = client.post("/api/control", json={"ir_gain": 128})
        assert res_wrap.status_code == 422
        res_zero = client.post("/api/control", json={"ir_gain": 0})
        assert res_zero.status_code == 422

        res_res = client.post("/api/control", json={"ir_resolution": "640x480"})
        assert res_res.status_code == 200
        assert cam.ir_resolution == (640, 480)
        assert res_res.json()["applied"]["ir_resolution"] == [640, 480]

        res_bad = client.post("/api/control", json={"ir_resolution": "320x240"})
        assert res_bad.status_code == 422


def test_studio_ir_compare_and_perception_and_audio(
    monkeypatch: pytest.MonkeyPatch,
    fake_audio_module: dict[str, Any],
    fake_perception_module: None,
) -> None:
    _install_pointcloud_stub_if_missing(monkeypatch)
    cam = FakeAstraProCamera()
    app = create_studio_app(camera=cam, manage_camera_lifecycle=True)
    with TestClient(app) as client:
        r_ir = client.post("/api/ir-compare")
        assert r_ir.status_code == 200
        ir_data = r_ir.json()
        assert len(base64.b64decode(ir_data["image_jpg_b64"])) > 500
        assert ir_data["active_metrics"]["speckle_contrast"] > ir_data["passive_metrics"]["speckle_contrast"]
        assert ir_data["active_metrics"]["laplacian_energy"] > ir_data["passive_metrics"]["laplacian_energy"]

        r_fl = client.post("/api/face-liveness")
        assert r_fl.status_code == 200
        fl_data = r_fl.json()
        assert fl_data["verdict"]["is_live_3d_face"] is True
        assert len(base64.b64decode(fl_data["annotated_jpg_b64"])) > 200

        r_b3 = client.post("/api/body-3d")
        assert r_b3.status_code == 200
        b3_data = r_b3.json()
        assert b3_data["pose"]["torso_distance_mm"] == 1200.0
        assert "hand_raised" in b3_data["pose"]["active_gestures"]

        r_doa = client.get("/api/audio-doa")
        assert r_doa.status_code == 200
        doa = r_doa.json()
        assert doa["azimuth_deg"] == pytest.approx(-15.5)
        assert doa["confidence"] == pytest.approx(0.87)


def test_studio_websocket_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_pointcloud_stub_if_missing(monkeypatch)
    cam = FakeAstraProCamera()
    app = create_studio_app(camera=cam, manage_camera_lifecycle=True)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/stream?stride=3") as ws:
            msg = ws.receive_json()
            assert msg["type"] == "frame"
            assert msg["stride"] == 3
            assert msg["precision"] == "100um"
            assert msg["rgb_depth_skew_ms"] == pytest.approx(2.5)
            assert msg["center_depth_mm"] is not None
            assert 0.0 < msg["valid_ratio"] <= 1.0
            assert len(base64.b64decode(msg["rgb_jpg_b64"])) > 200
            assert len(base64.b64decode(msg["depth_jpg_b64"])) > 200

            pts_bytes = base64.b64decode(msg["xyz_b64"])
            col_bytes = base64.b64decode(msg["rgb_b64"])
            n_pts = msg["point_count"]
            assert n_pts > 0
            assert len(pts_bytes) == n_pts * 3 * 4  # float32
            assert len(col_bytes) == n_pts * 3      # uint8
            xyz = np.frombuffer(pts_bytes, dtype=np.float32).reshape(n_pts, 3)
            assert np.all(np.isfinite(xyz))


def test_studio_websocket_stream_stride2_smooth1(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_pointcloud_stub_if_missing(monkeypatch)
    cam = FakeAstraProCamera()
    app = create_studio_app(camera=cam, manage_camera_lifecycle=True)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/stream?stride=2&smooth=1") as ws:
            msg1 = ws.receive_json()
            msg2 = ws.receive_json()
            assert msg1["type"] == "frame"
            assert msg1["stride"] == 2
            assert msg2["type"] == "frame"
            assert msg2["stride"] == 2
            assert msg2["frame_index"] > msg1["frame_index"]
            assert msg2["point_count"] > 0
            assert msg2["ir_resolution"] == [160, 120]
            xyz2 = np.frombuffer(base64.b64decode(msg2["xyz_b64"]), dtype=np.float32).reshape(
                msg2["point_count"], 3
            )
            assert np.all(np.isfinite(xyz2))
            assert msg2["center_depth_mm"] is not None


def test_studio_websocket_stream_ir_mode_despeckle(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_pointcloud_stub_if_missing(monkeypatch)
    cam = FakeAstraProCamera()
    app = create_studio_app(camera=cam, manage_camera_lifecycle=True)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/stream?stride=2&smooth=1&ir_mode=despeckle") as ws:
            msg1 = ws.receive_json()
            msg2 = ws.receive_json()
            assert msg1["type"] == "frame"
            assert msg1["stride"] == 2
            assert msg1["ir_resolution"] == [160, 120]
            assert len(base64.b64decode(msg1["ir_jpg_b64"])) > 200
            assert msg2["type"] == "frame"
            assert msg2["frame_index"] > msg1["frame_index"]
            assert msg2["ir_resolution"] == [160, 120]
            assert len(base64.b64decode(msg2["ir_jpg_b64"])) > 200


def test_cli_help_and_parser() -> None:
    parser = build_parser()
    for cmd in (
        ["doctor", "--no-open", "--json"],
        ["capture-all", "--out-dir", "tmp_out", "--precision", "1mm", "--warmup", "4"],
        ["laser-ir-compare", "--out-dir", "tmp_ir"],
        ["pointcloud", "--out", "a.ply", "--preview", "a.png", "--ascii", "--stride", "2"],
        ["audio-doa", "--duration", "1.5", "--gain-db", "30", "--save-wav", "out.wav", "--json"],
        ["face-liveness", "--frames", "2", "--out", "fl.png", "--json"],
        ["body-3d", "--frames", "2", "--out", "b3.png", "--json"],
        ["studio", "--host", "127.0.0.1", "--port", "9000"],
        ["benchmark-limits", "--cached", "--json"],
        ["benchmark-limits", "--run-live", "--frames", "20"],
        ["grasp-6dof", "--max-gripper-mm", "85.0", "--out", "g.png", "--json"],
        ["nav-bev", "--with-audio", "--out", "nav.png", "--vla-json", "vla.json"],
        ["reconstruct-mesh", "--frames", "12", "--stride", "2", "--out-obj", "m.obj", "--out-normals", "n.png"],
        ["vibrometer", "--frames", "60", "--out", "v.png", "--json"],
        ["spectral-material", "--out", "s.png", "--json"],
        ["deep-water-limits", "--cached", "--json"],
        ["deep-water-limits", "--run-live"],
        ["hdr-depth", "--out", "output/hdr_depth.png", "--json"],
        ["safety-fence", "--frames", "8", "--estop-mm", "650.0", "--warn-mm", "1300.0", "--out", "output/safety_fence.png", "--json"],
        ["metrology-qa", "--defect-mm", "5.0", "--out", "output/metrology_qa.png", "--json"],
    ):
        ns = parser.parse_args(cmd)
        assert ns.command == cmd[0]

    # Verify exact total subcommand count is 18
    sub_actions = [a for a in parser._actions if hasattr(a, "choices") and isinstance(a.choices, dict)]
    assert len(sub_actions) == 1
    assert len(sub_actions[0].choices) == 18

    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])
    assert exc_info.value.code == 0


def test_studio_embodied_robotics_endpoints(fake_audio_module: dict[str, Any]) -> None:
    class TabletopFakeCamera(FakeAstraProCamera):
        def read_synced(self, timeout_ms: int = 1500) -> SyncedFrameBundle:
            self.frame_idx += 1
            h, w = 240, 320
            depth_mm = np.full((h, w), 1100.0, dtype=np.float32)
            # Place a realistic 3D mound/box resting on the 1100mm plane (height 20..95 mm)
            yy, xx = np.mgrid[0:h, 0:w]
            dx = (xx - 160.0) / 9.0
            dy = (yy - 120.0) / 18.0
            dist2 = dx * dx + dy * dy
            obj_mask = dist2 <= 1.0
            depth_mm[obj_mask] = 1100.0 - (20.0 + 75.0 * np.sqrt(np.maximum(0.0, 1.0 - dist2[obj_mask]))).astype(np.float32)
            raw = np.round(depth_mm * 10.0).astype(np.uint16)
            d_intr = DEFAULT_DEPTH_INTRINSICS_640X480.scaled(w, h)
            r_intr = DEFAULT_RGB_INTRINSICS_640X480.scaled(w, h)
            depth = DepthFrame(
                raw=raw,
                depth_mm=depth_mm,
                precision=DepthPrecision.UM_100,
                timestamp_ns=2_000_000_000 + self.frame_idx * 33_333_333,
                device_timestamp_us=2_000_000 + self.frame_idx * 33_333,
                frame_index=self.frame_idx,
                intrinsics=d_intr,
            )
            rgb_bgr = np.full((h, w, 3), 120, dtype=np.uint8)
            rgb = RGBFrame(
                bgr=rgb_bgr,
                timestamp_ns=depth.timestamp_ns,
                frame_index=self.frame_idx,
                intrinsics=r_intr,
            )
            return SyncedFrameBundle(depth=depth, rgb=rgb, ir=None, rgb_depth_skew_ms=1.0)

    cam = TabletopFakeCamera()
    app = create_studio_app(camera=cam, manage_camera_lifecycle=True)
    with TestClient(app) as client:
        r_grasp = client.post("/api/embodied/grasp", json={"max_gripper_mm": 120.0})
        assert r_grasp.status_code == 200
        g = r_grasp.json()
        assert len(base64.b64decode(g["annotated_jpg_b64"])) > 500
        assert g["plane"] is not None
        assert len(g["objects"]) >= 1
        assert g["best_grasp_id"] is not None

        r_nav = client.post(
            "/api/embodied/nav",
            json={"with_audio_doa": True, "robot_width_mm": 420.0},
        )
        assert r_nav.status_code == 200
        n = r_nav.json()
        assert len(base64.b64decode(n["bev_jpg_b64"])) > 500
        assert n["safety_status"] in ("CLEAR", "CAUTION", "EMERGENCY_STOP")
        assert isinstance(n["best_heading_deg"], float)
        assert n["audio_target"] is not None
        assert n["vla_scene_graph"]["coordinate_frame"] == "camera_metric_mm_X_right_Y_down_Z_forward"
        assert "navigation_corridor" in n["vla_scene_graph"]


def test_studio_advanced_optics_endpoints() -> None:
    cam = FakeAstraProCamera()
    app = create_studio_app(camera=cam, manage_camera_lifecycle=True)
    with TestClient(app) as client:
        r_mesh = client.post("/api/optics/reconstruct-mesh", json={"frames": 6, "mesh_stride": 2})
        assert r_mesh.status_code == 200
        m = r_mesh.json()
        assert m["frames_integrated"] == 6
        assert m["vertex_count"] > 100
        assert m["triangle_count"] > 100
        assert m["median_sigma_mm"] >= 0.0
        assert len(base64.b64decode(m["preview_jpg_b64"])) > 500

        r_obj = client.get("/api/optics/latest-mesh.obj")
        assert r_obj.status_code == 200
        assert "model/obj" in r_obj.headers.get("content-type", "")
        assert "\nv " in r_obj.text
        assert "\nf " in r_obj.text

        r_vib = client.post("/api/optics/vibrometer", json={"frames": 30})
        assert r_vib.status_code == 200
        v = r_vib.json()
        assert v["frame_count"] == 30
        assert v["motion_regime"] in ("RESPIRATION_BAND", "MECHANICAL_VIBRATION", "STATIC_NOISE_FLOOR")
        assert len(base64.b64decode(v["hud_jpg_b64"])) > 500

        # Also test material scanner when IR stream is off (triggers read_ir_frame fallback)
        cam.set_ir_enabled(False)
        r_mat = client.post("/api/optics/material")
        assert r_mat.status_code == 200
        mat = r_mat.json()
        assert isinstance(mat["glass_hazard_detected"], bool)
        assert "STANDARD_DIFFUSE_MATTE" in mat["class_ratios"]
        assert "SPECULAR_OR_GLASS_HAZARD" in mat["class_percentages"]
        assert len(base64.b64decode(mat["hud_jpg_b64"])) > 500


def test_studio_hardware_limits_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    cam = FakeAstraProCamera()
    app = create_studio_app(camera=cam, manage_camera_lifecycle=True)
    with TestClient(app) as client:
        r = client.get("/api/hardware-limits")
        assert r.status_code == 200
        data = r.json()
        assert "silicon_registers" in data
        assert "usb_bus_matrix" in data
        assert "depth_precision_curve" in data
        assert "embodied_ai_verdict" in data
        assert "deep_water" in data
        dw = data["deep_water"]
        assert dw is not None
        assert "exp1_sonix_xu_and_dim_fps" in dw
        assert "exp2_laser_pipeline_latency_tdm" in dw
        assert "exp3_hole_software_filter_torture" in dw
        assert "exp4_hdr_ir_gain_exposure_sweep" in dw
        assert "exp5_planar_radial_warp_and_grazing" in dw
        assert "exp6_alsa_crosstalk_xhci_overrun" in dw
        assert "headline_summary" in dw

        import orbbec_pro.benchmark_limits as bl_mod

        monkeypatch.setattr(bl_mod, "load_cached_limits_report", lambda path=None: None)
        r_missing = client.get("/api/hardware-limits")
        assert r_missing.status_code == 404


def test_studio_safety_fence_hdr_and_metrology_endpoints() -> None:
    class IndustrialFakeCamera(FakeAstraProCamera):
        def __init__(self) -> None:
            super().__init__()
            self.mode = "safety"
            self.step = 0

        def read_synced(self, timeout_ms: int = 1500) -> SyncedFrameBundle:
            self.frame_idx += 1
            self.step += 1
            h, w = 240, 320
            d_intr = DEFAULT_DEPTH_INTRINSICS_640X480.scaled(w, h)
            r_intr = DEFAULT_RGB_INTRINSICS_640X480.scaled(w, h)
            ts_ns = 3_000_000_000 + self.frame_idx * 50_000_000

            if self.mode == "safety":
                # Approaching intruder moving from 1200mm toward camera at ~800mm/s
                depth_mm = np.full((h, w), 2800.0, dtype=np.float32)
                z_obj = max(580.0, 1200.0 - self.step * 45.0)
                depth_mm[90:150, 130:190] = np.float32(z_obj)
                ir_u16 = np.full((h, w), 400, dtype=np.uint16)
            elif self.mode == "hdr":
                depth_mm = np.full((h, w), 1400.0, dtype=np.float32)
                ir_u16 = np.full((h, w), 420, dtype=np.uint16)
                if self.ir_exposure <= 400:
                    # Low bracket recovers bright close region, misses dark far region
                    depth_mm[20:80, 20:80] = 520.0
                    ir_u16[20:80, 20:80] = 450
                    depth_mm[160:220, 220:300] = 0.0
                    ir_u16[160:220, 220:300] = 10
                elif self.ir_exposure >= 3000:
                    # High bracket recovers dark far region, saturates bright close region
                    depth_mm[20:80, 20:80] = 0.0
                    ir_u16[20:80, 20:80] = 1022
                    depth_mm[160:220, 220:300] = 2400.0
                    ir_u16[160:220, 220:300] = 480
                else:
                    # Nominal misses both extremes + has isolated flying pixels
                    depth_mm[20:80, 20:80] = 0.0
                    ir_u16[20:80, 20:80] = 1015
                    depth_mm[160:220, 220:300] = 0.0
                    ir_u16[160:220, 220:300] = 12
                    depth_mm[120, 160] = 700.0
                    depth_mm[122, 164] = 710.0
            else:
                # Metrology: flat table at 1000mm + rectangular parcel box 80mm tall
                depth_mm = np.full((h, w), 1000.0, dtype=np.float32)
                depth_mm[90:150, 120:200] = 920.0
                ir_u16 = np.full((h, w), 420, dtype=np.uint16)

            raw = np.clip(np.rint(depth_mm * 10.0), 0, 65535).astype(np.uint16)
            depth = DepthFrame(
                raw=raw,
                depth_mm=depth_mm,
                precision=DepthPrecision.UM_100,
                timestamp_ns=ts_ns,
                device_timestamp_us=ts_ns // 1000,
                frame_index=self.frame_idx,
                intrinsics=d_intr,
            )
            rgb = RGBFrame(
                bgr=np.full((h, w, 3), 120, dtype=np.uint8),
                timestamp_ns=ts_ns,
                frame_index=self.frame_idx,
                intrinsics=r_intr,
            )
            ir = IRFrame(
                ir_u16=ir_u16,
                laser_enabled=True,
                timestamp_ns=ts_ns,
                device_timestamp_us=ts_ns // 1000,
                frame_index=self.frame_idx,
            )
            return SyncedFrameBundle(depth=depth, rgb=rgb, ir=ir, rgb_depth_skew_ms=1.0)

    cam = IndustrialFakeCamera()
    app = create_studio_app(camera=cam, manage_camera_lifecycle=True)
    with TestClient(app) as client:
        # 1. ISO 15066 3D Safety Fence
        cam.mode = "safety"
        cam.step = 0
        r_sf = client.post(
            "/api/embodied/safety-fence",
            json={"estop_distance_mm": 650.0, "warning_distance_mm": 1300.0, "frames": 6},
        )
        assert r_sf.status_code == 200
        sf = r_sf.json()
        assert len(base64.b64decode(sf["annotated_jpg_b64"])) > 500
        st = sf["status"]
        assert st["zone_state"] in ("SAFE_GREEN", "WARNING_SLOWDOWN", "CRITICAL_ESTOP")
        assert 0.0 <= st["speed_override_scale"] <= 1.0
        assert st["nearest_intruder_mm"] is not None
        assert st["closing_speed_mm_s"] > 100.0
        assert st["ttc_sec"] is not None
        assert isinstance(st["velocity_xyz_mm_s"], list) and len(st["velocity_xyz_mm_s"]) == 3

        # Reject invalid estop >= warning
        r_sf_bad = client.post(
            "/api/embodied/safety-fence",
            json={"estop_distance_mm": 1300.0, "warning_distance_mm": 1200.0, "frames": 4},
        )
        assert r_sf_bad.status_code == 422

        # 2. 3-Bracket HDR Depth Fusion
        cam.mode = "hdr"
        orig_gain, orig_exp = cam.ir_gain, cam.ir_exposure
        r_hdr = client.post("/api/optics/hdr-depth")
        assert r_hdr.status_code == 200
        hdr = r_hdr.json()
        assert len(base64.b64decode(hdr["hud_jpg_b64"])) > 500
        assert hdr["hdr_fused_valid_ratio"] > hdr["single_nominal_valid_ratio"]
        assert hdr["coverage_gain_pct"] > 0.0
        assert hdr["flying_pixels_purged"] >= 2
        assert hdr["recovered_dark_or_far_pixels"] > 0
        assert hdr["recovered_bright_close_pixels"] > 0
        assert hdr["processing_ms"] >= 0.0
        # Camera original IR gain & exposure must be restored
        assert cam.ir_gain == orig_gain
        assert cam.ir_exposure == orig_exp

        # 3. 3D Riemann Volume Cubing & Planarity Defect QA
        cam.mode = "metrology"
        r_met = client.post("/api/optics/metrology", json={"defect_thresh_mm": 5.0})
        assert r_met.status_code == 200
        met = r_met.json()
        assert len(base64.b64decode(met["hud_jpg_b64"])) > 500
        assert len(met["items"]) >= 1
        item0 = met["items"][0]
        assert len(item0["obb_lwh_mm"]) == 3
        assert item0["integrated_volume_cm3"] > 0.0
        assert 0.0 < item0["fill_factor"] <= 1.15
        assert item0["shipping_dim_weight_kg"] > 0.0
        assert met["total_integrated_volume_cm3"] >= item0["integrated_volume_cm3"] - 0.1
        pl = met["planarity"]
        assert pl is not None
        assert pl["qa_grade"] in ("GRADE_A_PRECISION", "GRADE_B_STANDARD", "DEFECT_WARPED")
        assert pl["flatness_rms_mm"] >= 0.0
        assert pl["peak_to_valley_mm"] >= 0.0
        assert pl["max_bulge_mm"] >= 0.0
        assert pl["max_dent_mm"] >= 0.0
        assert isinstance(pl["bulge_defect_count"], int)
        assert isinstance(pl["dent_defect_count"], int)
        assert isinstance(pl["iso_pass"], bool)


def test_cli_deep_water_limits_cached(capsys: pytest.CaptureFixture[str]) -> None:
    rc_txt = main(["deep-water-limits", "--cached"])
    assert rc_txt == 0
    out_txt = capsys.readouterr().out
    assert "Deep-Water Bare-Metal Torture Limits" in out_txt
    assert "Sonix XU" in out_txt
    assert "Laser / TDM" in out_txt

    rc_json = main(["deep-water-limits", "--cached", "--json"])
    assert rc_json == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["schema_version"] == "1.0.0"
    assert "exp1_sonix_xu_and_dim_fps" in parsed
    assert "exp2_laser_pipeline_latency_tdm" in parsed
    assert "exp4_hdr_ir_gain_exposure_sweep" in parsed
    assert "headline_summary" in parsed


def test_cli_benchmark_limits_cached(capsys: pytest.CaptureFixture[str]) -> None:
    rc_txt = main(["benchmark-limits", "--cached"])
    assert rc_txt == 0
    out_txt = capsys.readouterr().out
    assert "Silicon Limits Dossier" in out_txt
    assert "USB 2.0" in out_txt

    rc_json = main(["benchmark-limits", "--cached", "--json"])
    assert rc_json == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["schema_version"] == "1.0.0"
    assert "silicon_registers" in parsed
    assert "usb_bus_matrix" in parsed


def test_cli_doctor_no_open_json(
    capsys: pytest.CaptureFixture[str],
    fake_audio_module: dict[str, Any],
) -> None:
    rc = main(["doctor", "--no-open", "--json"])
    assert rc == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert "os" in data
    assert "python" in data
    assert data["telemetry"] is None
    assert data["audio_device"] == "hw:99,0"


def test_cli_ascii_doa_format() -> None:
    doa = SoundDOA(
        azimuth_deg=30.0,
        tdoa_us=80.0,
        confidence=0.92,
        rms_left_dbfs=-24.0,
        rms_right_dbfs=-18.0,
        peak_dbfs=-6.0,
        dominant_freq_hz=1000.0,
    )
    rendered = _render_ascii_doa(doa)
    assert "+30.0 deg" in rendered
    assert "^" in rendered
    assert "dBFS" in rendered


def test_high_speed_depth_burst_restore_across_endpoints_and_errors() -> None:
    class RecordingBurstCamera(FakeAstraProCamera):
        def __init__(self) -> None:
            super().__init__()
            self.observed_during_read: list[tuple[tuple[int, int], bool]] = []
            self.fail_on_read: int | None = None
            self.read_calls = 0

        def read_synced(self, timeout_ms: int = 1500) -> SyncedFrameBundle:
            self.read_calls += 1
            self.observed_during_read.append((self.ir_resolution, self.ir_enabled))
            if self.fail_on_read is not None and self.read_calls >= self.fail_on_read:
                raise RuntimeError("Simulated mid-burst USB glitch")
            return super().read_synced(timeout_ms=timeout_ms)

    cam = RecordingBurstCamera()
    assert cam.ir_resolution == (1280, 1024)
    assert cam.ir_enabled is True

    # Direct context manager test with simulated exception
    with pytest.raises(RuntimeError, match="Simulated burst failure"):
        with _high_speed_depth_burst(cam, keep_ir_vga=False):
            assert cam.ir_resolution == (640, 480)
            assert cam.ir_enabled is False
            raise RuntimeError("Simulated burst failure")
    assert cam.ir_resolution == (1280, 1024)
    assert cam.ir_enabled is True

    with pytest.raises(RuntimeError, match="Simulated HDR failure"):
        with _high_speed_depth_burst(cam, keep_ir_vga=True):
            assert cam.ir_resolution == (640, 480)
            assert cam.ir_enabled is True
            raise RuntimeError("Simulated HDR failure")
    assert cam.ir_resolution == (1280, 1024)
    assert cam.ir_enabled is True

    # Endpoint tests across vibrometer, safety-fence, reconstruct-mesh, hdr-depth
    app = create_studio_app(camera=cam, manage_camera_lifecycle=True)
    with TestClient(app) as client:
        for endpoint, body, expected_ir_en in (
            ("/api/optics/vibrometer", {"frames": 30}, False),
            ("/api/embodied/safety-fence", {"estop_distance_mm": 650.0, "warning_distance_mm": 1300.0, "frames": 4}, False),
            ("/api/optics/reconstruct-mesh", {"frames": 4, "mesh_stride": 2}, False),
            ("/api/optics/hdr-depth", None, True),
        ):
            cam.observed_during_read.clear()
            res = client.post(endpoint, json=body) if body is not None else client.post(endpoint)
            assert res.status_code == 200, f"{endpoint} failed: {res.text}"
            assert cam.observed_during_read, f"{endpoint} made no read_synced calls"
            assert all(
                r == ((640, 480), expected_ir_en) for r in cam.observed_during_read
            ), f"{endpoint} did not run at VGA high-speed burst: {cam.observed_during_read[:5]}"
            assert cam.ir_resolution == (1280, 1024), f"{endpoint} failed to restore SXGA resolution"
            assert cam.ir_enabled is True, f"{endpoint} failed to restore ir_enabled=True"

        # Verify reconstruct-mesh uses isolated per-app temporary directory (not /tmp/orbbec_latest_mesh.obj)
        mesh_path_str = app.state.studio_state["latest_mesh_path"]
        assert mesh_path_str is not None
        assert "orbbec_studio_" in mesh_path_str
        assert mesh_path_str != "/tmp/orbbec_latest_mesh.obj"

        # Verify exception mid-burst inside an endpoint still restores SXGA + IR enabled
        cam.read_calls = 0
        cam.fail_on_read = 3
        res_err = client.post("/api/optics/vibrometer", json={"frames": 30})
        assert res_err.status_code == 500
        assert cam.ir_resolution == (1280, 1024)
        assert cam.ir_enabled is True


def test_websocket_tolerates_transient_timeouts(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_pointcloud_stub_if_missing(monkeypatch)

    class FlakyTimeoutCamera(FakeAstraProCamera):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def read_synced(self, timeout_ms: int = 1500) -> SyncedFrameBundle:
            self.calls += 1
            if self.calls <= 2:
                raise TimeoutError("Transient hot-switch timeout")
            return super().read_synced(timeout_ms=timeout_ms)

    cam = FlakyTimeoutCamera()
    app = create_studio_app(camera=cam, manage_camera_lifecycle=True)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/stream?stride=3") as ws:
            msg = ws.receive_json()
            assert msg["type"] == "frame"
            assert msg["point_count"] > 0
            assert cam.calls >= 3


def test_cli_subcommand_handlers_with_mock_camera(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fake_audio_module: dict[str, Any],
) -> None:
    import orbbec_pro.hal as hal_mod

    class MockCLIAstraProCamera(FakeAstraProCamera):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__()
            self.extrinsics = None
            if "precision" in kwargs:
                self.precision = DepthPrecision(kwargs["precision"])
            if "enable_ir" in kwargs:
                self.ir_enabled = bool(kwargs["enable_ir"])

        def read_synced(self, timeout_ms: int = 1500) -> SyncedFrameBundle:
            self.frame_idx += 1
            h, w = 120, 160
            yy, xx = np.mgrid[0:h, 0:w]
            depth_mm = np.full((h, w), 1050.0, dtype=np.float32)
            # Tabletop parcel / object bump so grasp, metrology, safety, vibro & mesh all see structure
            z_bump = max(620.0, 960.0 - (self.frame_idx % 8) * 20.0)
            depth_mm[45:75, 60:100] = np.float32(z_bump)
            scale = 10.0 if self.precision == DepthPrecision.UM_100 else 1.0
            raw = np.clip(np.rint(depth_mm * scale), 0, 65535).astype(np.uint16)
            d_intr = DEFAULT_DEPTH_INTRINSICS_640X480.scaled(w, h)
            r_intr = DEFAULT_RGB_INTRINSICS_640X480.scaled(w, h)
            ts_ns = 5_000_000_000 + self.frame_idx * 33_333_333
            depth = DepthFrame(
                raw=raw,
                depth_mm=depth_mm,
                precision=self.precision,
                timestamp_ns=ts_ns,
                device_timestamp_us=ts_ns // 1000,
                frame_index=self.frame_idx,
                intrinsics=d_intr,
            )
            rgb_bgr = np.zeros((h, w, 3), dtype=np.uint8)
            rgb_bgr[..., 0] = (xx * 255 // max(1, w - 1)).astype(np.uint8)
            rgb_bgr[..., 1] = (yy * 255 // max(1, h - 1)).astype(np.uint8)
            rgb_bgr[..., 2] = 130
            rgb = RGBFrame(
                bgr=rgb_bgr,
                timestamp_ns=ts_ns,
                frame_index=self.frame_idx,
                intrinsics=r_intr,
            )
            ir = None
            if self.ir_enabled:
                ir_u16 = np.full((h, w), 420, dtype=np.uint16)
                ir = IRFrame(
                    ir_u16=ir_u16,
                    laser_enabled=True,
                    timestamp_ns=ts_ns,
                    device_timestamp_us=ts_ns // 1000,
                    frame_index=self.frame_idx,
                )
            return SyncedFrameBundle(depth=depth, rgb=rgb, ir=ir, rgb_depth_skew_ms=1.2)

    monkeypatch.setattr(hal_mod, "AstraProCamera", MockCLIAstraProCamera)

    # 1. grasp-6dof
    grasp_png = tmp_path / "grasp.png"
    assert main(["grasp-6dof", "--max-gripper-mm", "120", "--out", str(grasp_png), "--json"]) == 0
    grasp_out = json.loads(capsys.readouterr().out)
    assert grasp_png.is_file()
    assert "objects" in grasp_out

    # 2. nav-bev
    nav_png = tmp_path / "nav.png"
    vla_json = tmp_path / "vla.json"
    assert main(["nav-bev", "--with-audio", "--out", str(nav_png), "--vla-json", str(vla_json)]) == 0
    nav_txt = capsys.readouterr().out
    assert "Bird's-Eye Navigation" in nav_txt
    assert nav_png.is_file()
    assert vla_json.is_file()
    assert "navigation_corridor" in json.loads(vla_json.read_text(encoding="utf-8"))

    # 3. hdr-depth
    hdr_png = tmp_path / "hdr.png"
    assert main(["hdr-depth", "--out", str(hdr_png), "--json"]) == 0
    hdr_out = json.loads(capsys.readouterr().out)
    assert hdr_png.is_file()
    assert hdr_out["brackets_fused"] == 3

    # 4. safety-fence
    sf_png = tmp_path / "safety.png"
    assert main(["safety-fence", "--frames", "4", "--estop-mm", "650", "--warn-mm", "1300", "--out", str(sf_png), "--json"]) == 0
    sf_out = json.loads(capsys.readouterr().out)
    assert sf_png.is_file()
    assert sf_out["zone_state"] in ("SAFE_GREEN", "WARNING_SLOWDOWN", "CRITICAL_ESTOP")

    # 5. metrology-qa
    met_png = tmp_path / "metrology.png"
    assert main(["metrology-qa", "--defect-mm", "5.0", "--out", str(met_png), "--json"]) == 0
    met_out = json.loads(capsys.readouterr().out)
    assert met_png.is_file()
    assert "total_integrated_volume_cm3" in met_out

    # 6. spectral-material
    mat_png = tmp_path / "material.png"
    assert main(["spectral-material", "--out", str(mat_png), "--json"]) == 0
    mat_out = json.loads(capsys.readouterr().out)
    assert mat_png.is_file()
    assert "class_ratios" in mat_out

    # 7. vibrometer
    vib_png = tmp_path / "vibro.png"
    assert main(["vibrometer", "--frames", "12", "--out", str(vib_png), "--json"]) == 0
    vib_out = json.loads(capsys.readouterr().out)
    assert vib_png.is_file()
    assert vib_out["frame_count"] == 12

    # 8. reconstruct-mesh
    mesh_obj = tmp_path / "mesh.obj"
    normals_png = tmp_path / "normals.png"
    assert main(["reconstruct-mesh", "--frames", "4", "--stride", "2", "--out-obj", str(mesh_obj), "--out-normals", str(normals_png)]) == 0
    mesh_txt = capsys.readouterr().out
    assert "Mesh Reconstructor" in mesh_txt
    assert mesh_obj.is_file()
    assert normals_png.is_file()
    assert "\nv " in mesh_obj.read_text(encoding="utf-8")


def test_macos_spusb_parser_and_hackintosh_doctor_hint(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import orbbec_pro.cli as cli_mod
    import orbbec_pro.hal as hal_mod

    nested_spusb = [
        {
            "_name": "USB31Bus",
            "_items": [
                {
                    "_name": "USB2.0 Hub",
                    "vendor_id": "0x05e3  (Genesys Logic, Inc.)",
                    "product_id": "0x0608",
                    "location_id": "0x14200000 / 3",
                    "_items": [
                        {
                            "_name": "ORBBEC Depth Sensor",
                            "vendor_id": "0x2bc5",
                            "product_id": "0x0403 (Orbbec)",
                            "location_id": "0x14210000 / 4",
                        },
                        {
                            "_name": "Astra Pro HD Camera",
                            "vendor_id": "0x2bc5",
                            "product_id": "0x0501",
                        },
                    ],
                },
                {
                    "_name": "Unrelated Keyboard",
                    "vendor_id": "0x046d",
                    "product_id": "0xc52b",
                },
            ],
        }
    ]
    parsed = cli_mod._parse_macos_spusb_items(nested_spusb)
    assert parsed == [
        {
            "vid_pid": "05e3:0608",
            "role": "Internal Genesys USB 2.0 Hub",
            "dev_node": "0x14200000 / 3",
            "rw_accessible": True,
        },
        {
            "vid_pid": "2bc5:0403",
            "role": "Astra Pro 3D Depth/IR + UAC Mic",
            "dev_node": "0x14210000 / 4",
            "rw_accessible": True,
        },
        {
            "vid_pid": "2bc5:0501",
            "role": "Astra Pro UVC 720p RGB",
            "dev_node": "IOUSB",
            "rw_accessible": True,
        },
    ]

    # Mock macOS doctor with no USB devices -> Hackintosh HSxx / USBMap.kext hint
    monkeypatch.setattr(cli_mod.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(cli_mod, "_scan_macos_usb_orbbec", lambda: [])
    monkeypatch.setattr(cli_mod, "_scan_macos_rgb_devices", lambda: [])
    monkeypatch.setattr(hal_mod, "find_openni2_dir", lambda: None)

    assert main(["doctor", "--no-open", "--json"]) == 0
    doc_empty = json.loads(capsys.readouterr().out)
    assert doc_empty["os"] == "Darwin"
    assert doc_empty["usb_devices"] == []
    assert any(
        "HSxx" in err and "USBMap.kext" in err and "05e3:0608" in err
        for err in doc_empty["errors"]
    )

    # Human-readable Darwin empty USB output also reports none matching
    assert main(["doctor", "--no-open"]) == 0
    human_out = capsys.readouterr().out
    assert "USB Devices   : None matching 2bc5:0403 / 2bc5:0501" in human_out

    # Depth present without RGB camera -> TCC / Camera permission + 5V power hint
    monkeypatch.setattr(
        cli_mod,
        "_scan_macos_usb_orbbec",
        lambda: [
            {
                "vid_pid": "2bc5:0403",
                "role": "Astra Pro 3D Depth/IR + UAC Mic",
                "dev_node": "0x14210000 / 4",
                "rw_accessible": True,
            }
        ],
    )
    assert main(["doctor", "--no-open", "--json"]) == 0
    doc_no_rgb = json.loads(capsys.readouterr().out)
    assert any(
        "Privacy & Security -> Camera" in err and "5V" in err
        for err in doc_no_rgb["errors"]
    )
