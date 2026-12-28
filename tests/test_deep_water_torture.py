"""Tests for Deep-Water Silicon Reverse-Engineering & Bare-Metal Torture Suite.

Verifies all offline mathematical, ABI, and signal-processing helpers
deterministically without touching USB, and validates strict RFC-8259 JSON schema
and physical invariants of the cached ``docs/assets/deep_water_limits_report.json``.
"""

from __future__ import annotations

import ctypes
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from orbbec_pro.deep_water_torture import (
    DEFAULT_DEEP_WATER_REPORT_PATH,
    GRAZING_ANGLE_BINS_DEG,
    RADIAL_WARP_RINGS,
    SONIX_XU_GUID,
    SONIX_XU_UNIT_ID,
    UVCIOC_CTRL_QUERY,
    UVC_SET_CUR,
    UvcXuControlQuery,
    analyze_audio_crosstalk_and_dropouts,
    analyze_edge_flying_pixels,
    analyze_grazing_incidence_curve,
    analyze_planar_radial_warp,
    compute_ir_speckle_laplacian_energy,
    compute_tdm_strobe_ceiling,
    decode_uvc_get_info,
    load_cached_deep_water_report,
    sanitize_json_payload,
    select_hdr_depth_brackets,
    uvc_xu_readonly_query,
)


# ---------------------------------------------------------------------------
# Offline ABI, safety & pure-math unit tests (no USB required)
# ---------------------------------------------------------------------------


def test_uvc_xu_abi_layout_and_readonly_safety_guard() -> None:
    """Verify x86_64 C struct alignment (16B), ioctl 0xC0107521, and strict write block."""
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        assert ctypes.sizeof(UvcXuControlQuery) == 16
        assert UVCIOC_CTRL_QUERY == 0xC0107521

    # Strict read-only guard MUST reject UVC_SET_CUR (0x01) before calling ioctl
    with pytest.raises(ValueError, match="non-read-only"):
        uvc_xu_readonly_query(fd=-1, unit=3, selector=1, query=UVC_SET_CUR, size=2)
    with pytest.raises(ValueError, match="non-read-only"):
        uvc_xu_readonly_query(fd=-1, unit=3, selector=3, query=0x00, size=2)

    info = decode_uvc_get_info(0x1B)  # bits 0,1,3,4 set
    assert info["supports_get"] is True
    assert info["supports_set"] is True
    assert info["disabled_by_auto"] is False
    assert info["autoupdate"] is True
    assert info["asynchronous"] is True


def test_ir_speckle_laplacian_and_tdm_strobe_ceiling() -> None:
    """Verify speckle Laplacian contrast and 2-camera TDM ceiling formulas."""
    flat = np.full((64, 64), 200, dtype=np.uint16)
    assert compute_ir_speckle_laplacian_energy(flat) == pytest.approx(0.0, abs=1e-6)

    # Checkerboard speckle pattern (alternating 100 and 500) => |lap| = 4 * 400 = 1600
    yy, xx = np.mgrid[0:64, 0:64]
    speckle = np.where((xx + yy) % 2 == 0, 500, 100).astype(np.uint16)
    assert compute_ir_speckle_laplacian_energy(speckle) == pytest.approx(1600.0, rel=1e-4)

    tdm = compute_tdm_strobe_ceiling(
        dark_latencies_ms=[65.0, 70.0, 68.0, 69.0],
        recovery_latencies_ms=[95.0, 100.0, 98.0, 99.0],
        frame_period_ms=33.333,
        guard_ms=5.0,
    )
    assert tdm["valid"] is True
    # Strict mean cycle: 2 * (68 + 98 + 5) = 342 ms => 2.924 Hz
    assert tdm["strict_zero_overlap_mean_cycle_ms"] == pytest.approx(342.0, abs=0.2)
    assert tdm["strict_zero_overlap_per_camera_hz"] == pytest.approx(1000.0 / 342.0, rel=1e-3)
    assert tdm["conservative_per_camera_hz"] < tdm["strict_zero_overlap_per_camera_hz"]
    assert tdm["pipelined_per_camera_hz"] > tdm["conservative_per_camera_hz"]


def test_analyze_edge_flying_pixels_detects_bridging_artifacts() -> None:
    """Detect exact isolated bridging pixels along a >80mm depth step discontinuity."""
    h, w = 60, 80
    frame = np.full((h, w), 1000.0, dtype=np.float32)
    frame[:, 40:] = 2000.0  # 1000 mm step wall at x=40

    # Clean sharp edge has 0 flying pixels (every edge pixel has >= 5 same-plane neighbors)
    clean_res = analyze_edge_flying_pixels(np.stack([frame, frame], axis=0))
    assert clean_res["step_edge_pixel_count_mean"] > 0
    assert clean_res["edge_flying_pixel_count_mean"] == 0.0

    # Inject 5 isolated bridging pixels at intermediate depth (1500 mm) along the seam
    noisy = frame.copy()
    for y in (10, 20, 30, 40, 50):
        noisy[y, 40] = 1500.0  # >80 mm from both 1000 and 2000, 0 neighbors within ±25 mm
    noisy_res = analyze_edge_flying_pixels(np.stack([noisy, noisy], axis=0))
    assert noisy_res["edge_flying_pixel_count_mean"] == pytest.approx(5.0, abs=0.01)


def test_select_hdr_depth_brackets_synthetic_union_gain() -> None:
    """3-bracket HDR union must recover both saturated near and dark far regions."""
    h, w = 40, 60
    # Nominal (96, 1049): sees middle 20..40 cols cleanly, loses near glare (0..10) & far dark (50..60)
    m_low = np.zeros((h, w), dtype=bool)
    m_low[:, 0:35] = True  # recovers near glare, loses far

    m_nom = np.zeros((h, w), dtype=bool)
    m_nom[:, 10:50] = True

    m_high = np.zeros((h, w), dtype=bool)
    m_high[:, 20:60] = True  # recovers far dark, saturates near

    grid_points = [
        {
            "ir_gain": 48,
            "ir_exposure": 350,
            "depth_valid_ratio": float(np.mean(m_low)),
            "near_zone_valid_ratio": 1.0,
            "far_zone_valid_ratio": 0.0,
            "ir_saturated_pixel_pct": 0.0,
            "pixel_temporal_sigma_mm": 1.5,
        },
        {
            "ir_gain": 96,
            "ir_exposure": 1049,
            "depth_valid_ratio": float(np.mean(m_nom)),
            "near_zone_valid_ratio": 0.5,
            "far_zone_valid_ratio": 0.5,
            "ir_saturated_pixel_pct": 2.0,
            "pixel_temporal_sigma_mm": 1.2,
        },
        {
            "ir_gain": 192,
            "ir_exposure": 3800,
            "depth_valid_ratio": float(np.mean(m_high)),
            "near_zone_valid_ratio": 0.0,
            "far_zone_valid_ratio": 1.0,
            "ir_saturated_pixel_pct": 18.0,
            "pixel_temporal_sigma_mm": 1.4,
        },
    ]
    masks = {(48, 350): m_low, (96, 1049): m_nom, (192, 3800): m_high}

    res = select_hdr_depth_brackets(grid_points, masks)
    assert res["valid"] is True
    assert res["bracket_low_antiglare"]["ir_gain"] == 48
    assert res["bracket_nominal"]["ir_gain"] == 96
    assert res["bracket_high_dark_boost"]["ir_gain"] == 192
    assert res["union_3bracket_valid_ratio"] == pytest.approx(1.0, abs=1e-5)
    assert res["absolute_coverage_gain_pct_pts"] == pytest.approx(33.333, abs=0.1)


def test_analyze_planar_radial_warp_recovers_known_curvature() -> None:
    """Synthetic radial quadratic depth bowl Z(r) = 1500 - 16*r^2 recovers warp accurately."""
    h, w = 240, 320
    fx = fy = 285.0
    cx, cy = 160.0, 120.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    r_max = np.hypot(cx, cy)
    r_norm = np.hypot(xx - cx, yy - cy) / r_max

    # Corners bow 16 mm closer to camera than optical center => positive signed residual at edge
    depth_mm = 1500.0 - 16.0 * (r_norm ** 2)
    res = analyze_planar_radial_warp(
        depth_mm, fx=fx, fy=fy, cx=cx, cy=cy, inlier_thresh_mm=20.0, ransac_iters=200
    )
    assert res["valid"] is True
    assert res["plane_coverage_of_frame_pct"] > 95.0
    assert len(res["radial_rings"]) == len(RADIAL_WARP_RINGS)
    assert all(r["populated"] for r in res["radial_rings"])
    # Quadratic warp center-to-corner should closely match +16.0 mm (within 1.0 mm)
    assert res["quadratic_radial_warp_center_to_corner_mm"] == pytest.approx(16.0, abs=1.0)
    assert res["center_to_edge_warp_mm"] > 8.0


def test_analyze_grazing_incidence_curve_bins_tilted_planes() -> None:
    """Synthetic fronto-parallel (0 deg) + grazing (~74 deg) planes populate expected bins."""
    h, w = 120, 160
    fx = fy = 285.0
    cx, cy = 80.0, 60.0
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))

    # Left half: fronto-parallel plane Z = 1500 mm (incidence angle < 20 deg)
    # Right half: steep tilted plane n = (sin 76°, 0, -cos 76°) passing through (X=100, Z=1500)
    theta_rad = np.radians(76.0)
    nx, nz = np.sin(theta_rad), -np.cos(theta_rad)
    # X*nx + Z*nz = d0 => Z * ((u-cx)/fx * nx + nz) = d0
    d0 = 100.0 * nx + 1500.0 * nz
    denom = ((uu - cx) / fx) * nx + nz
    z_tilted = np.where(denom < -1e-3, d0 / denom, 0.0)

    depth = np.where(uu < 75, 1500.0, z_tilted)
    depth = np.where((depth > 400.0) & (depth < 5000.0), depth, 0.0)

    res = analyze_grazing_incidence_curve(
        depth, fx=fx, fy=fy, cx=cx, cy=cy, patch_size=7, stride=4
    )
    assert len(res["bins"]) == len(GRAZING_ANGLE_BINS_DEG)
    by_lo = {b["angle_bin_deg"][0]: b for b in res["bins"]}
    assert by_lo[0.0]["populated"] is True
    assert by_lo[0.0]["median_roughness_mm"] < 0.5
    # Steep right half should populate the [60, 72) or [72, 82) grazing bin
    assert by_lo[60.0]["populated"] or by_lo[72.0]["populated"]
    assert res["max_usable_grazing_angle_deg"] is not None
    assert res["max_usable_grazing_angle_deg"] >= 60.0


def test_analyze_audio_crosstalk_detects_dropouts_and_1khz_sof_whine() -> None:
    """Detect injected zero-run dropouts, ALSA overrun stderr, and 1 kHz USB SOF tone."""
    fs = 16000
    n = fs
    rng = np.random.default_rng(7)
    t = np.arange(n, dtype=np.float64) / fs

    # White noise floor + 1 kHz USB SOF whine tone (-30 dBFS) + DC offset (+120)
    noise = rng.normal(0.0, 20.0, size=(n, 2))
    tone_1k = 1000.0 * np.sin(2.0 * np.pi * 1000.0 * t)[:, np.newaxis]
    sig = np.round(noise + tone_1k + 120.0).astype(np.int16)

    # Inject two xHCI zero-run dropouts (16 samples and 32 samples)
    sig[1000:1016, :] = 0
    sig[8000:8032, :] = 0

    res = analyze_audio_crosstalk_and_dropouts(
        sig,
        sample_rate=fs,
        wall_duration_s=1.012,
        expected_duration_s=1.0,
        stderr_text="overrun!!! (at least 12.3 ms long)\n",
    )
    assert res["sample_count_per_ch"] == 16000
    assert res["zero_run_dropouts"] == 2
    assert res["max_zero_run_samples"] == 32
    assert res["alsa_overrun_warnings"] == 1
    assert res["dc_offset_left_i16"] == pytest.approx(120.0, abs=5.0)
    assert res["usb_sof_harmonics"]["1000Hz"]["tone_snr_db"] > 25.0
    assert res["usb_sof_harmonics"]["2000Hz"]["tone_snr_db"] < 15.0


def test_sanitize_json_payload_and_missing_cache(tmp_path: Path) -> None:
    """NaN/Inf become None and missing cache path returns None."""
    cleaned = sanitize_json_payload(
        {"a": float("nan"), "b": float("inf"), "c": np.float32(1.5), "d": np.int64(7)}
    )
    assert cleaned == {"a": None, "b": None, "c": 1.5, "d": 7}
    assert load_cached_deep_water_report(tmp_path / "missing.json") is None


# ---------------------------------------------------------------------------
# Live Cached Dossier Validation (docs/assets/deep_water_limits_report.json)
# ---------------------------------------------------------------------------


def test_cached_deep_water_report_schema_and_physical_invariants() -> None:
    """Validate strict RFC-8259 JSON schema & physical invariants of live Astra Pro run."""
    assert DEFAULT_DEEP_WATER_REPORT_PATH.is_file(), (
        f"Missing live deep-water report at {DEFAULT_DEEP_WATER_REPORT_PATH}"
    )

    def _reject_nonstandard(token: str) -> None:
        raise ValueError(f"Non-RFC8259 JSON token found: {token}")

    raw_text = DEFAULT_DEEP_WATER_REPORT_PATH.read_text(encoding="utf-8")
    parsed_strict = json.loads(raw_text, parse_constant=_reject_nonstandard)
    assert isinstance(parsed_strict, dict)

    report = load_cached_deep_water_report()
    assert report is not None

    for key in (
        "schema_version",
        "generated_at_utc",
        "total_duration_s",
        "exp1_sonix_xu_and_dim_fps",
        "exp2_laser_pipeline_latency_tdm",
        "exp3_hole_software_filter_torture",
        "exp4_hdr_ir_gain_exposure_sweep",
        "exp5_planar_radial_warp_and_grazing",
        "exp6_alsa_crosstalk_xhci_overrun",
        "headline_summary",
    ):
        assert key in report, f"Missing top-level key {key}"

    # --- Exp 1: Sonix XU read-only audit & 720p dim-light sweep ---
    e1 = report["exp1_sonix_xu_and_dim_fps"]
    xu = e1["sonix_xu_readonly_audit"]
    assert xu["unit_id"] == SONIX_XU_UNIT_ID
    assert xu["guid"] == SONIX_XU_GUID
    assert xu["strictly_read_only"] is True
    assert xu["write_queries_issued"] == 0
    assert xu["struct_size_bytes"] == 16
    assert len(xu["selectors"]) == 8
    present_sels = [k for k, v in xu["selectors"].items() if v.get("present")]
    assert len(present_sels) >= 1, "Expected at least 1 active Sonix XU selector"

    dim = e1["dim_light_720p_fps_unlock"]
    for blc in ("0", "1", "2", "3"):
        assert blc in dim["backlight_compensation_sweep"]
        entry = dim["backlight_compensation_sweep"][blc]
        assert entry["frames_captured"] >= 20
        assert entry["actual_fps"] > 1.0
        assert entry["brightness_mean_luma"] is not None

    # --- Exp 2: Command-to-photon latency & 2-cam TDM ceiling ---
    e2 = report["exp2_laser_pipeline_latency_tdm"]
    assert e2["cycles_executed"] == 4
    assert len(e2["cycles"]) == 4
    assert e2["baseline_lapE_on"] > 5.0
    e2_sum = e2["summary"]
    assert e2_sum["command_to_dark_photon_mean_ms"] is not None
    assert e2_sum["command_to_dark_photon_mean_ms"] > 0.0
    assert e2_sum["command_to_speckle_recovery_mean_ms"] is not None
    assert e2_sum["command_to_speckle_recovery_mean_ms"] > 0.0
    tdm = e2["two_camera_tdm_strobe_ceiling"]
    assert tdm["valid"] is True
    assert 0.5 <= tdm["strict_zero_overlap_per_camera_hz"] <= 15.0

    # --- Exp 3: HOLE_FILTER & SOFTWARE_FILTER torture ---
    e3 = report["exp3_hole_software_filter_torture"]
    hf = e3["hole_filter"]
    assert hf["restored_ok"] is True
    assert hf["hole_filter_1_on"]["frames_analyzed"] == 12
    assert hf["hole_filter_0_off"]["frames_analyzed"] == 12
    assert 0.0 < hf["hole_filter_1_on"]["valid_ratio_mean"] <= 1.0
    assert 0.0 < hf["hole_filter_0_off"]["valid_ratio_mean"] <= 1.0
    assert e3["software_filter"]["restored"] is True

    # --- Exp 4: 3x4 IR_GAIN x IR_EXPOSURE HDR sweep ---
    e4 = report["exp4_hdr_ir_gain_exposure_sweep"]
    assert len(e4["grid_points"]) == 12
    assert e4["factory_restored"]["verified"] is True
    hdr = e4["optimal_3bracket_hdr"]
    assert hdr["valid"] is True
    assert hdr["union_3bracket_valid_ratio"] >= hdr["nominal_valid_ratio"]

    # --- Exp 5: Planar radial warp & grazing incidence ---
    e5 = report["exp5_planar_radial_warp_and_grazing"]
    assert e5["frames_fused"] == 16
    warp = e5["planar_radial_warp"]
    assert warp["valid"] is True
    assert warp["plane_pixel_count"] >= 100
    assert len(warp["radial_rings"]) == 4
    graz = e5["grazing_incidence_curve"]
    assert len(graz["bins"]) == 6
    assert graz["continuous_surface_patches"] > 50

    # --- Exp 6: ALSA audio crosstalk & xHCI overrun under max USB load ---
    e6 = report["exp6_alsa_crosstalk_xhci_overrun"]
    assert e6["usb_idle"]["sample_count_per_ch"] == 16000
    load_aud = e6["usb_max_load_37mbps"]["audio_metrics"]
    assert load_aud["sample_count_per_ch"] == 16000
    assert "1000Hz" in load_aud["usb_sof_harmonics"]
    vload = e6["usb_max_load_37mbps"]["concurrent_video_load"]
    assert vload["depth_640x480_fps"] >= 20.0
    assert vload["ir_640x480_fps"] >= 20.0
    assert vload["estimated_aggregate_usb_mbps"] >= 25.0
