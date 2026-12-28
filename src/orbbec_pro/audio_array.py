"""Dual-microphone array discovery, ALSA gain control, capture & GCC-PHAT acoustic DOA."""

from __future__ import annotations

import os
import re
import select
import shutil
import subprocess
import sys
import time

import numpy as np

from orbbec_pro.types import AudioChunk, SoundDOA

_ALSA_CARD_RE = re.compile(r"^\s*(\d+)\s+\[([^\]]+)\]\s*:\s*(.*)$")


def discover_astra_audio_device() -> str | None:
    """Discover the Orbbec Astra Pro stereo microphone input device (Linux ALSA / macOS CoreAudio)."""
    if sys.platform.startswith("linux"):
        cards_path = "/proc/asound/cards"
        try:
            with open(cards_path, encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()
        except OSError:
            return None

        for idx, line in enumerate(lines):
            m = _ALSA_CARD_RE.match(line)
            if not m:
                continue
            card_num = m.group(1)
            card_id = m.group(2).strip()
            desc = m.group(3)
            next_desc = lines[idx + 1] if idx + 1 < len(lines) else ""
            combined = f"{card_id} {desc} {next_desc}".lower()
            if "astra pro" in combined or "orbbec" in combined:
                target = card_id if card_id else card_num
                return f"hw:{target},0"
        return None

    if sys.platform == "darwin":
        try:
            import sounddevice as sd  # type: ignore[import-not-found]
        except ImportError:
            return None
        try:
            devices = sd.query_devices()
        except Exception:
            return None
        for dev in devices:
            name = str(dev.get("name", ""))
            max_in = int(dev.get("max_input_channels", 0))
            if "astra pro" in name.lower() and max_in >= 2:
                return name
        return None

    return None


def set_mic_gain_db(gain_db: float = 24.0, card: str | None = None) -> bool:
    """Set Astra Pro ALSA microphone capture gain in dB (clamped to 0..60 dB, 0.5 dB/step)."""
    if not sys.platform.startswith("linux"):
        return False
    if shutil.which("amixer") is None:
        return False

    target_card = card
    if target_card is None:
        dev = discover_astra_audio_device()
        if dev and dev.startswith("hw:"):
            target_card = dev[3:].split(",", 1)[0].strip() or "Pro"
        elif dev:
            target_card = dev
        else:
            target_card = "Pro"

    clamped = float(np.clip(gain_db, 0.0, 60.0))
    step = int(round(clamped * 2.0))
    cmd = ["amixer", "-q", "-c", str(target_card), "sset", "Mic", str(step), "unmute"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3.0, check=False)
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def capture_audio_chunk(
    duration_sec: float = 1.0,
    device: str | None = None,
    sample_rate: int = 16000,
) -> AudioChunk:
    """Capture stereo S16_LE PCM audio from Astra Pro mic array (arecord on Linux, sounddevice fallback)."""
    if duration_sec <= 0.0:
        raise ValueError(f"duration_sec must be > 0, got {duration_sec}")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}")

    dev = device if device is not None else discover_astra_audio_device()
    if dev is None:
        raise RuntimeError("No Orbbec Astra Pro audio input device found")

    num_frames = int(round(duration_sec * sample_rate))
    num_bytes = num_frames * 4  # 2 channels * 2 bytes (S16_LE)

    if sys.platform.startswith("linux") and shutil.which("arecord") is not None:
        cmd = [
            "arecord",
            "-q",
            "-D",
            dev,
            "-f",
            "S16_LE",
            "-c",
            "2",
            "-r",
            str(sample_rate),
            "-t",
            "raw",
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        chunks: list[bytes] = []
        bytes_read = 0
        deadline = time.monotonic() + duration_sec + 3.0
        try:
            assert proc.stdout is not None
            fd = proc.stdout.fileno()
            while bytes_read < num_bytes:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise TimeoutError(
                        f"Timed out capturing {duration_sec:.2f}s audio from {dev} "
                        f"(got {bytes_read}/{num_bytes} bytes)"
                    )
                ready, _, _ = select.select([fd], [], [], remaining)
                if not ready:
                    continue
                data = os.read(fd, min(65536, num_bytes - bytes_read))
                if not data:
                    break
                chunks.append(data)
                bytes_read += len(data)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=1.0)

        stderr_text = ""
        if proc.stderr is not None:
            try:
                stderr_text = proc.stderr.read().decode("utf-8", errors="ignore").strip()
            except OSError:
                pass
            proc.stderr.close()
        if proc.stdout is not None:
            proc.stdout.close()

        raw = b"".join(chunks)
        if len(raw) < num_bytes:
            detail = f": {stderr_text}" if stderr_text else ""
            raise RuntimeError(
                f"Short audio read from {dev}: got {len(raw)}/{num_bytes} bytes{detail}"
            )

        samples = np.frombuffer(raw[:num_bytes], dtype="<i2").reshape(num_frames, 2).copy()
        return AudioChunk(
            samples_i16=samples,
            sample_rate=sample_rate,
            timestamp_ns=time.monotonic_ns(),
        )

    # Fallback path (macOS / non-ALSA environments)
    try:
        import sounddevice as sd  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Neither ALSA 'arecord' nor Python 'sounddevice' is available for audio capture"
        ) from exc

    arr = sd.rec(
        num_frames,
        samplerate=sample_rate,
        channels=2,
        dtype="int16",
        device=dev,
    )
    sd.wait()
    samples = np.asarray(arr, dtype=np.int16).reshape(num_frames, 2).copy()
    return AudioChunk(
        samples_i16=samples,
        sample_rate=sample_rate,
        timestamp_ns=time.monotonic_ns(),
    )


def _dbfs(linear_amp: float) -> float:
    return float(20.0 * np.log10(max(linear_amp, 1e-6)))


def estimate_sound_doa(
    chunk: AudioChunk,
    mic_spacing_m: float = 0.056,
    speed_of_sound: float = 343.0,
) -> SoundDOA:
    """Estimate acoustic Direction-of-Arrival via band-limited 16x-interpolated GCC-PHAT.

    Sign convention (CH0 = left mic, CH1 = right mic):
        tdoa_us = (t_left - t_right) * 1e6
        Positive tdoa_us / positive azimuth_deg means the sound arrives at the right mic first
        (source located to the right of broadside center).
    """
    if mic_spacing_m <= 0.0:
        raise ValueError(f"mic_spacing_m must be > 0, got {mic_spacing_m}")
    if speed_of_sound <= 0.0:
        raise ValueError(f"speed_of_sound must be > 0, got {speed_of_sound}")

    samples = np.asarray(chunk.samples_i16)
    if samples.ndim != 2 or samples.shape[1] != 2:
        raise ValueError(f"samples_i16 must have shape (N, 2), got {samples.shape}")

    n = samples.shape[0]
    fs = float(chunk.sample_rate)
    if n < 16 or fs <= 0.0:
        return SoundDOA(
            azimuth_deg=0.0,
            tdoa_us=0.0,
            confidence=0.0,
            rms_left_dbfs=-120.0,
            rms_right_dbfs=-120.0,
            peak_dbfs=-120.0,
            dominant_freq_hz=0.0,
        )

    sig = samples.astype(np.float64) / 32768.0
    left = sig[:, 0]
    right = sig[:, 1]

    rms_l = float(np.sqrt(np.mean(left * left)))
    rms_r = float(np.sqrt(np.mean(right * right)))
    peak_lin = float(np.max(np.abs(sig)))
    rms_l_dbfs = _dbfs(rms_l)
    rms_r_dbfs = _dbfs(rms_r)
    peak_dbfs = _dbfs(peak_lin)

    # DC removal
    left_ac = left - float(np.mean(left))
    right_ac = right - float(np.mean(right))

    # Dominant frequency from Hann-windowed mono mix in [80, 7500] Hz
    win = np.hanning(n)
    n_fft_spec = 1 << max(8, (n - 1).bit_length())
    mono = 0.5 * (left_ac + right_ac)
    spec_mag = np.abs(np.fft.rfft(mono * win, n=n_fft_spec))
    spec_freqs = np.fft.rfftfreq(n_fft_spec, d=1.0 / fs)
    spec_band = (spec_freqs >= 80.0) & (spec_freqs <= min(7500.0, fs * 0.49))
    if np.any(spec_band) and float(np.max(spec_mag[spec_band])) > 1e-9:
        band_indices = np.flatnonzero(spec_band)
        dom_idx = int(band_indices[int(np.argmax(spec_mag[band_indices]))])
        dominant_freq_hz = float(spec_freqs[dom_idx])
    else:
        dominant_freq_hz = 0.0

    # Silence guard
    rms_mean = 0.5 * (rms_l + rms_r)
    if rms_mean < 1e-5:
        return SoundDOA(
            azimuth_deg=0.0,
            tdoa_us=0.0,
            confidence=0.0,
            rms_left_dbfs=rms_l_dbfs,
            rms_right_dbfs=rms_r_dbfs,
            peak_dbfs=peak_dbfs,
            dominant_freq_hz=dominant_freq_hz,
        )

    # Band-limited GCC-PHAT with 16x frequency-domain zero-padded IFFT interpolation
    interp = 16
    max_tau_sec = mic_spacing_m / speed_of_sound
    # Use a power-of-two base FFT length large enough to avoid circular wrap-around
    min_pad = n + int(np.ceil(max_tau_sec * fs)) * 2 + 16
    n_fft_base = 1 << max(10, (min_pad - 1).bit_length())
    n_fft_interp = n_fft_base * interp

    x_l = np.fft.rfft(left_ac * win, n=n_fft_base)
    x_r = np.fft.rfft(right_ac * win, n=n_fft_base)
    cross = x_l * np.conj(x_r)

    freqs = np.fft.rfftfreq(n_fft_base, d=1.0 / fs)
    f_low = 150.0
    f_high = min(7200.0, fs * 0.48)
    passband = (freqs >= f_low) & (freqs <= f_high)

    phat = np.zeros_like(cross)
    mag = np.abs(cross[passband])
    # Suppress near-zero spectral bins so noise floor isn't amplified to unit magnitude
    eps = max(float(np.max(mag)) * 1e-6, 1e-12) if mag.size > 0 else 1e-12
    phat[passband] = cross[passband] / np.maximum(mag, eps)

    cc = np.fft.irfft(phat, n=n_fft_interp)

    max_lag_idx = int(np.floor(max_tau_sec * fs * interp))
    max_lag_idx = max(1, min(max_lag_idx, n_fft_interp // 2 - 1))

    # Arrange symmetric window: indices [-max_lag_idx .. 0 .. +max_lag_idx]
    cc_win = np.concatenate((cc[-max_lag_idx:], cc[: max_lag_idx + 1]))
    peak_pos = int(np.argmax(cc_win))
    peak_val = float(cc_win[peak_pos])

    # Parabolic sub-bin refinement around peak
    offset = 0.0
    if 0 < peak_pos < cc_win.size - 1:
        y0 = float(cc_win[peak_pos - 1])
        y1 = float(cc_win[peak_pos])
        y2 = float(cc_win[peak_pos + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-15:
            offset = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))

    lag_bins = (peak_pos - max_lag_idx) + offset
    tau_sec = float(np.clip(lag_bins / (fs * interp), -max_tau_sec, max_tau_sec))
    tdoa_us = tau_sec * 1e6
    sin_theta = float(np.clip(speed_of_sound * tau_sec / mic_spacing_m, -1.0, 1.0))
    azimuth_deg = float(np.degrees(np.arcsin(sin_theta)))

    # Confidence from peak-to-background z-score & sidelobe ratio, gated by RMS level
    bg_rms = max(float(np.std(cc)), 1e-12)
    z_score = max(peak_val, 0.0) / bg_rms
    conf_z = float(np.clip((z_score - 3.5) / 16.5, 0.0, 1.0))

    # Secondary peak: strongest local maximum outside ±45 us main-lobe guard
    guard_bins = max(4, int(np.ceil(45e-6 * fs * interp)))
    if cc_win.size >= 3 and peak_val > 0.0:
        local_max = (cc_win[1:-1] >= cc_win[:-2]) & (cc_win[1:-1] >= cc_win[2:])
        cand_idx = np.flatnonzero(local_max) + 1
        other_peaks = cand_idx[np.abs(cand_idx - peak_pos) > guard_bins]
        if other_peaks.size > 0:
            max_side = max(float(np.max(cc_win[other_peaks])), 0.0)
            ratio = peak_val / max(max_side, 1e-12)
            conf_side = float(np.clip((ratio - 1.1) / 1.9, 0.0, 1.0))
        else:
            # No competing local peak within the physical delay window
            conf_side = 1.0
    else:
        conf_side = 0.0

    avg_dbfs = _dbfs(rms_mean)
    snr_gate = float(np.clip((avg_dbfs - (-72.0)) / 18.0, 0.0, 1.0))
    confidence = float(np.clip((0.65 * conf_z + 0.35 * conf_side) * snr_gate, 0.0, 1.0))

    return SoundDOA(
        azimuth_deg=azimuth_deg,
        tdoa_us=tdoa_us,
        confidence=confidence,
        rms_left_dbfs=rms_l_dbfs,
        rms_right_dbfs=rms_r_dbfs,
        peak_dbfs=peak_dbfs,
        dominant_freq_hz=dominant_freq_hz,
    )
