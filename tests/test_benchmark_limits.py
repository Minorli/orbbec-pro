"""Tests for Silicon Limits & Hardware Torture Benchmark Suite.

Verifies offline mathematical & statistical helpers deterministically and
validates schema + physical invariants of the cached hardware_limits_report.json
dossier without requiring exclusive USB access.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from orbbec_pro.benchmark_limits import (
    DEFAULT_DISTANCE_BUCKETS_MM,
    DEFAULT_REPORT_PATH,
    USB2_PRACTICAL_CEILING_MBPS,
    analyze_depth_precision_stack,
    analyze_s2d_table,
    analyze_superres_lateral_detail,
    compute_interval_stats,
    compute_theoretical_quantization,
    load_cached_limits_report,
    synthesize_embodied_ai_verdict,
)


# ---------------------------------------------------------------------------
# Offline pure-math & statistical unit tests (no USB required)
# ---------------------------------------------------------------------------


def test_compute_theoretical_quantization_quadratic_scaling() -> None:
    """ΔZ(Z) must scale strictly as Z² / (f_px * B_mm * subpixel_factor)."""
    res = compute_theoretical_quantization(
        zpd_mm=120.0,
        zpps_mm=0.1042,
        emitter_dcmos_cm=7.5,
        param_coeff=4.0,
        pixel_size_factor=2.0,
    )
    steps = res["delta_z_mm_at_distance"]
    assert res["baseline_ld_to_ir_mm"] == pytest.approx(75.0, rel=1e-4)
    assert steps["1000"] > 0.0
    # Quadratic Z² scaling invariants
    assert steps["2000"] == pytest.approx(steps["1000"] * 4.0, rel=1e-3)
    assert steps["3000"] == pytest.approx(steps["1000"] * 9.0, rel=1e-3)
    assert steps["5000"] == pytest.approx(steps["1000"] * 25.0, rel=1e-3)
    assert steps["500"] == pytest.approx(steps["1000"] * 0.25, rel=1e-3)

    with pytest.raises(ValueError):
        compute_theoretical_quantization(0.0, 0.1, 7.5, 4.0)


def test_analyze_s2d_table_synthetic() -> None:
    """Synthetic PS1080-style S2D LUT extracts range and quadratic step growth."""
    # Realistic PrimeSense disparity curve: Z(s) = 345600 / (1085 - s) mm
    shifts = np.arange(2048, dtype=np.float64)
    s2d = np.zeros(2048, dtype=np.float64)
    valid = (shifts >= 300) & (shifts <= 1040)
    z = 345600.0 / (1085.0 - shifts[valid])
    in_range = (z >= 450.0) & (z <= 8000.0)
    idx_valid = np.flatnonzero(valid)[in_range]
    s2d[idx_valid] = np.round(z[in_range], 1)

    res = analyze_s2d_table(s2d)
    assert res["entries"] == 2048
    assert res["nonzero_count"] > 500
    assert res["min_nonzero_depth_mm"] == pytest.approx(450.0, abs=5.0)
    assert res["max_table_depth_mm"] >= 7000.0
    assert res["monotonic_direction"] == "increasing"

    d1000 = res["delta_z_mm_at_distance"]["1000"]["delta_z_mm"]
    d2000 = res["delta_z_mm_at_distance"]["2000"]["delta_z_mm"]
    d3000 = res["delta_z_mm_at_distance"]["3000"]["delta_z_mm"]
    assert d1000 is not None and d2000 is not None and d3000 is not None
    # Theoretical step for Z = C / (s0 - s) is Z^2 / C => 1000^2/345600 = 2.89 mm
    assert d1000 == pytest.approx(1000.0**2 / 345600.0, rel=0.05)
    assert d2000 == pytest.approx(d1000 * 4.0, rel=0.05)
    assert d3000 == pytest.approx(d1000 * 9.0, rel=0.05)


def test_analyze_depth_precision_stack_synthetic() -> None:
    """Synthetic 48-frame 100um stack recovers sigma, step, ~4x fusion, and <0.1mm ROI."""
    rng = np.random.default_rng(42)
    n_frames, h, w = 48, 80, 120
    stack_mm = np.zeros((n_frames, h, w), dtype=np.float64)

    # Left half: planar target at 1000 mm, step 2.5 mm, sigma ~1.2 mm
    near_noise = rng.normal(0.0, 1.2, size=(n_frames, h, 60))
    near_z = 1000.0 + np.round(near_noise / 2.5) * 2.5
    stack_mm[:, :, :60] = near_z

    # Right half: planar target at 2200 mm, step 10.0 mm, sigma ~5.0 mm
    far_noise = rng.normal(0.0, 5.0, size=(n_frames, h, 60))
    far_z = 2200.0 + np.round(far_noise / 10.0) * 10.0
    stack_mm[:, :, 60:] = far_z

    # Add a small invalid hole patch to verify always_valid masking
    stack_mm[10, 0:5, 0:5] = 0.0

    raw_u16 = np.round(stack_mm * 10.0).astype(np.uint16)
    res = analyze_depth_precision_stack(raw_u16, unit_scale_mm=0.1, roi_size=30)

    assert res["frames_captured"] == 48
    assert res["fusion_disjoint_blocks"] == 3
    assert res["always_valid_pixel_count"] == h * w - 25

    by_lo = {b["bucket_mm"][0]: b for b in res["buckets"]}
    b_near = by_lo[800]
    b_far = by_lo[1800]
    assert b_near["populated"] is True
    assert b_far["populated"] is True
    assert b_near["quantization_step_100um_mm"] == pytest.approx(2.5, abs=0.1)
    assert b_far["quantization_step_100um_mm"] == pytest.approx(10.0, abs=0.2)
    assert b_far["single_frame_sigma_mm"] > b_near["single_frame_sigma_mm"] * 2.0
    # 16-frame averaging must markedly cut noise (~3-4x)
    assert b_near["fused_16frame_sigma_mm"] < b_near["single_frame_sigma_mm"] * 0.5
    assert b_far["fused_16frame_sigma_mm"] < b_far["single_frame_sigma_mm"] * 0.5

    roi = res["global_best_planar_roi_30x30"]
    assert roi is not None
    # 30x30 = 900 pixels => sigma / 30 ~ 0.04 mm < 0.1 mm!
    assert roi["roi_30x30_mean_sigma_mm"] < 0.1


def test_analyze_superres_lateral_detail_detects_duplication_vs_true_detail() -> None:
    """Distinguishes 2x pixel-duplicated depth from true SXGA fine lateral detail."""
    # Construct a VGA scene with smooth ramp + edges
    yy, xx = np.mgrid[0:480, 0:640].astype(np.float32)
    d_vga = 1500.0 + 0.5 * xx + 0.3 * yy + 80.0 * (xx > 320).astype(np.float32)

    # Case 1: Pure 2x nearest-neighbor duplication into 1280x1024
    d_dup = np.zeros((1024, 1280), dtype=np.float32)
    d_dup[32:992, :] = np.repeat(np.repeat(d_vga, 2, axis=0), 2, axis=1)
    res_dup = analyze_superres_lateral_detail(d_dup, d_vga)
    assert res_dup["verdict"] == "pixel_duplicated_2x_from_vga"
    assert res_dup["native_1280x1024_matched_crop"]["block_2x2_nonzero_var_ratio"] < 0.01

    # Case 2: Genuine high-frequency lateral pattern above VGA Nyquist
    yy_hi, xx_hi = np.mgrid[0:1024, 0:1280].astype(np.float32)
    d_true = np.zeros((1024, 1280), dtype=np.float32)
    d_true[32:992, :] = np.repeat(np.repeat(d_vga, 2, axis=0), 2, axis=1)
    # Add fine 3-pixel ridges (spatial frequency 0.33 cyc/px > 0.25 VGA Nyquist)
    d_true[32:992, :] += 12.0 * np.sin(2.0 * np.pi * xx_hi[32:992, :] / 3.0)
    res_true = analyze_superres_lateral_detail(d_true, d_vga)
    assert res_true["verdict"] == "true_higher_lateral_detail"
    assert res_true["ratios_native_vs_vga_bilinear"]["laplacian_energy_ratio"] > 1.5


def test_compute_interval_stats_and_missing_cache(tmp_path: Path) -> None:
    """Verify FPS/jitter calculation and missing cache behavior."""
    # 31 timestamps spaced exactly 33.333 ms apart => 30.0 FPS
    ts = [int(i * 33_333_333) for i in range(31)]
    stats = compute_interval_stats(ts)
    assert stats["frames_captured"] == 31
    assert stats["actual_fps"] == pytest.approx(30.0, rel=1e-3)
    assert stats["interval_p50_ms"] == pytest.approx(33.333, abs=0.01)
    assert stats["interval_std_ms"] == pytest.approx(0.0, abs=0.01)

    assert load_cached_limits_report(tmp_path / "does_not_exist.json") is None


# ---------------------------------------------------------------------------
# Cached Hardware Limits Dossier validation (runs offline on real capture)
# ---------------------------------------------------------------------------


def test_cached_hardware_limits_report_schema_and_invariants() -> None:
    """Validate docs/assets/hardware_limits_report.json generated on live Astra Pro."""
    assert DEFAULT_REPORT_PATH.is_file(), (
        f"Expected live benchmark report at {DEFAULT_REPORT_PATH}. "
        "Run `python -m orbbec_pro.benchmark_limits` with camera available."
    )
    report = load_cached_limits_report()
    assert report is not None

    for key in (
        "schema_version",
        "generated_at_utc",
        "silicon_registers",
        "usb_bus_matrix",
        "depth_precision_curve",
        "embodied_ai_verdict",
    ):
        assert key in report, f"Missing top-level key: {key}"

    # 1. Silicon registers & identity
    sil = report["silicon_registers"]
    ident = sil["identity"]
    assert ident["usb_vid"].lower() == "0x2bc5"
    assert ident["usb_pid"].lower() == "0x0403"
    assert ident["serial_number"] != ""
    assert ident["firmware_version"] != ""

    stream_props = sil["depth_stream_properties"]
    for req_stream_prop in (
        "ZERO_PLANE_DISTANCE",
        "ZERO_PLANE_PIXEL_SIZE",
        "EMITTER_DCMOS_DISTANCE",
        "DCMOS_RCMOS_DISTANCE",
        "CONST_SHIFT",
        "PIXEL_SIZE_FACTOR",
        "MAX_SHIFT",
        "PARAM_COEFF",
        "SHIFT_SCALE",
        "CLOSE_RANGE",
        "HOLE_FILTER",
        "GAIN",
    ):
        assert req_stream_prop in stream_props
        assert isinstance(stream_props[req_stream_prop]["supported"], bool)

    dev_props = sil["device_module_properties"]
    for req_dev_prop in (
        "APC_ENABLED",
        "LASER_CURRENT",
        "RT_IR_TEMP",
        "RT_LDMP_TEMP",
        "TEMP_COMP",
        "IRFLOOD_STATE",
        "LDP_STATUS",
        "LDP_NOISE_VALUE",
        "LDP_PS_DATA",
        "USB_SPEED",
        "PUBLIC_BOARD_VERSION",
    ):
        assert req_dev_prop in dev_props
        assert isinstance(dev_props[req_dev_prop]["supported"], bool)

    # Strict RFC 8259 JSON check (reject any NaN / Infinity JSON constants)
    import json as _json

    def _reject_nonstandard(token: str) -> None:
        raise ValueError(f"Non-RFC8259 JSON constant found: {token}")

    raw_json_text = DEFAULT_REPORT_PATH.read_text(encoding="utf-8")
    _json.loads(raw_json_text, parse_constant=_reject_nonstandard)

    # Triangulation model mathematical invariants
    tri = sil["triangulation_model"]
    assert tri, "Triangulation model must be populated from ZPD/ZPPS/LDDIS/PARAM_COEFF"
    assert 50.0 <= tri["zpd_mm"] <= 300.0, f"Unexpected ZPD: {tri['zpd_mm']}"
    assert 50.0 <= tri["baseline_ld_to_ir_mm"] <= 120.0
    dz_map = tri["delta_z_mm_at_distance"]
    assert 0.5 <= dz_map["1000"] <= 10.0, f"Unexpected 1m ΔZ: {dz_map['1000']}"
    assert dz_map["2000"] == pytest.approx(dz_map["1000"] * 4.0, rel=1e-2)
    assert dz_map["5000"] == pytest.approx(dz_map["1000"] * 25.0, rel=1e-2)

    # S2D LUT vs theoretical triangulation model cross-check (within 10% at 1m & 2m)
    s2d_100 = sil["s2d_table_100um"]
    if s2d_100.get("supported"):
        s2d_1m = s2d_100["delta_z_mm_at_distance"]["1000"]["delta_z_mm"]
        s2d_2m = s2d_100["delta_z_mm_at_distance"]["2000"]["delta_z_mm"]
        assert s2d_1m == pytest.approx(dz_map["1000"], rel=0.10)
        assert s2d_2m == pytest.approx(dz_map["2000"], rel=0.10)

    # 2. USB 2.0 multi-stream bus matrix
    usb = report["usb_bus_matrix"]
    assert usb["usb2_practical_ceiling_mbps"] == pytest.approx(USB2_PRACTICAL_CEILING_MBPS)
    modes = usb["modes"]
    expected_modes = (
        "depth_640x480_100um_solo",
        "depth_640x480_plus_rgb_640x480_mjpg",
        "depth_640x480_plus_rgb_1280x720_mjpg",
        "triple_vga_depth_rgb_ir640",
        "triple_hd_depth_rgb_ir1280",
        "super_res_depth_1280x1024_7fps",
    )
    for m_name in expected_modes:
        assert m_name in modes, f"Missing USB matrix mode: {m_name}"
        m = modes[m_name]
        assert isinstance(m["supported"], bool)
        if m["supported"]:
            assert m["aggregate_usb_wire_mbps"] > 0.0
            assert m["usb2_ceiling_pct"] > 0.0

    # Solo Depth 640x480@30 must sustain ~30 FPS
    solo = modes["depth_640x480_100um_solo"]
    assert solo["supported"] is True
    assert solo["streams"]["depth"]["actual_fps"] >= 25.0

    # 3. Empirical depth precision curve
    curve = report["depth_precision_curve"]
    assert curve["frames_captured"] == 48
    assert len(curve["buckets"]) == len(DEFAULT_DISTANCE_BUCKETS_MM)
    populated = [b for b in curve["buckets"] if b["populated"]]
    assert len(populated) >= 1, "At least one distance bucket must be populated in live scene"
    for b in populated:
        assert b["pixel_count"] >= 10
        assert b["single_frame_sigma_mm"] >= 0.0
        assert b["quantization_step_100um_mm"] is not None
        assert b["quantization_step_100um_mm"] > 0.0
        assert b["fused_16frame_sigma_mm"] is not None
        assert b["fused_16frame_sigma_mm"] <= b["single_frame_sigma_mm"] + 0.05

    roi = curve["global_best_planar_roi_30x30"]
    assert roi is not None
    assert roi["roi_30x30_mean_sigma_mm"] >= 0.0

    # 4. Embodied AI verdict synthesis & round-trip check
    verdict = report["embodied_ai_verdict"]
    for v_key in (
        "manipulation_0_45_to_1_2m",
        "indoor_mobile_slam_0_5_to_4_5m",
        "sub_mm_micro_motion_roi",
        "dark_night_vision_0_lux",
        "software_unlocks_vs_silicon_walls",
    ):
        assert v_key in verdict

    re_synthesized = synthesize_embodied_ai_verdict(sil, usb, curve)
    assert re_synthesized["manipulation_0_45_to_1_2m"]["status"] == verdict["manipulation_0_45_to_1_2m"]["status"]
