#!/usr/bin/env python3
"""Procedural + sample-hybrid spatial ambient & footstep audio engine for 3DGS videos.

Pure numpy + scipy.signal (48 kHz 16-bit stereo WAV). Reads a scene audio spec JSON
(ambience layers, walk trajectories, one-shot events, reverb environment) and renders
a broadcast-clean stereo WAV ready for ffmpeg muxing.
"""
from __future__ import annotations

import argparse
import json
import math
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, lfilter, resample_poly, sosfilt


def pink_noise(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    scale = np.ones_like(freqs)
    scale[1:] = 1.0 / np.sqrt(freqs[1:])
    pink = np.fft.irfft(spec * scale, n=n)
    return pink / (np.std(pink) + 1e-8)


def brown_noise(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n)
    b, a = butter(2, 120.0 / (sr * 0.5), btype="low")
    out = lfilter(b, a, white)
    return out / (np.std(out) + 1e-8)


def bandpass(x: np.ndarray, sr: int, lo: float, hi: float, order: int = 3) -> np.ndarray:
    nyq = sr * 0.5
    lo_n = max(lo / nyq, 1e-4)
    hi_n = min(hi / nyq, 0.99)
    if lo_n >= hi_n:
        hi_n = min(lo_n + 0.05, 0.99)
    sos = butter(order, [lo_n, hi_n], btype="band", output="sos")
    return sosfilt(sos, x)


def lowpass(x: np.ndarray, sr: int, cutoff: float, order: int = 2) -> np.ndarray:
    sos = butter(order, min(max(cutoff / (sr * 0.5), 1e-4), 0.99), btype="low", output="sos")
    return sosfilt(sos, x)


def stereo_pan_gains(pan: float) -> tuple[float, float]:
    p = float(np.clip(pan, -1.0, 1.0))
    theta = (p + 1.0) * 0.25 * math.pi
    return math.cos(theta), math.sin(theta)


def synth_wind(n: int, sr: int, cfg: dict, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / sr
    strength = float(cfg.get("strength", 0.5))
    leaf_rustle = float(cfg.get("leaf_rustle", 0.6))
    gust_peaks = cfg.get("gust_peaks", [])
    out = np.zeros((n, 2), dtype=np.float64)

    base = 0.40 + 0.14 * np.sin(2 * math.pi * 0.17 * t + 0.4)
    for gp in gust_peaks:
        base = base + 0.40 * np.exp(-0.5 * ((t - float(gp)) / 1.7) ** 2)

    for ch in range(2):
        g_env = np.clip(base + 0.10 * np.sin(2 * math.pi * (0.29 - 0.06 * ch) * t + 1.7 * ch), 0.12, 1.15)
        low_w = bandpass(pink_noise(n, sr, rng), sr, 110.0, 340.0, order=2) * (0.14 * g_env)
        mid_w = bandpass(pink_noise(n, sr, rng), sr, 400.0, 920.0, order=3) * (0.065 * (g_env ** 1.5))
        rustle_lfo = 0.55 + 0.45 * np.sin(2 * math.pi * (0.8 + 0.12 * ch) * t + 2.1 * ch)
        leaves = bandpass(pink_noise(n, sr, rng), sr, 2100.0, 6800.0, order=2) * (
            0.05 * leaf_rustle * (g_env ** 1.7) * rustle_lfo
        )
        out[:, ch] = (low_w + mid_w + leaves) * strength
    return out


def synth_campfire(n: int, sr: int, cfg: dict, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / sr
    strength = float(cfg.get("strength", 0.5))
    pan = float(cfg.get("pan", 0.0))
    dur_s = n / sr

    rumble = brown_noise(n, sr, rng) * (0.06 * (0.75 + 0.25 * np.sin(2 * math.pi * 1.3 * t)))
    flutter_mod = np.clip(lowpass(rng.standard_normal(n), sr, 14.0), -1.0, 1.0) * 0.5 + 0.5
    flutter = bandpass(pink_noise(n, sr, rng), sr, 240.0, 950.0, order=2) * (0.035 * flutter_mod)

    crackles = np.zeros(n, dtype=np.float64)
    for _ in range(int(dur_s * 14)):
        pos = int(rng.integers(0, max(1, n - int(0.03 * sr))))
        plen = int(rng.uniform(0.0025, 0.012) * sr)
        if pos + plen >= n:
            continue
        pt = np.arange(plen) / sr
        env = np.exp(-pt / rng.uniform(0.0008, 0.0032))
        burst = bandpass(rng.standard_normal(plen), sr, rng.uniform(1600, 3200), rng.uniform(4500, 9000), order=2)
        burst = burst / (np.max(np.abs(burst)) + 1e-8) * env * rng.uniform(0.04, 0.18)
        crackles[pos : pos + plen] += burst

    mono = (rumble + flutter + crackles) * strength
    gl, gr = stereo_pan_gains(pan)
    return np.column_stack([mono * gl, mono * gr])


def synth_rain(n: int, sr: int, cfg: dict, rng: np.random.Generator) -> np.ndarray:
    strength = float(cfg.get("strength", 0.5))
    dur_s = n / sr
    out = np.zeros((n, 2), dtype=np.float64)
    for ch in range(2):
        # Distant rain sheet + mid-high drizzle
        sheet = bandpass(pink_noise(n, sr, rng), sr, 450.0, 7500.0, order=2) * 0.075
        body = bandpass(pink_noise(n, sr, rng), sr, 160.0, 500.0, order=2) * 0.035
        drops = np.zeros(n, dtype=np.float64)
        for _ in range(int(dur_s * 28 * strength)):
            pos = int(rng.integers(0, max(1, n - int(0.02 * sr))))
            dlen = int(rng.uniform(0.003, 0.011) * sr)
            if pos + dlen >= n:
                continue
            dt = np.arange(dlen) / sr
            d_sig = bandpass(rng.standard_normal(dlen), sr, rng.uniform(1800, 4200), rng.uniform(5500, 10500), order=2)
            d_sig = d_sig / (np.max(np.abs(d_sig)) + 1e-8) * np.exp(-dt / rng.uniform(0.001, 0.0035))
            drops[pos : pos + dlen] += d_sig * rng.uniform(0.02, 0.09)
        out[:, ch] = (sheet + body + drops) * strength
    return out


def synth_river(n: int, sr: int, cfg: dict, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / sr
    strength = float(cfg.get("strength", 0.5))
    pan = float(cfg.get("pan", 0.0))
    mod1 = 0.65 + 0.35 * np.sin(2 * math.pi * 0.55 * t + 0.3)
    mod2 = 0.65 + 0.35 * np.sin(2 * math.pi * 1.15 * t + 1.9)
    rush = bandpass(pink_noise(n, sr, rng), sr, 280.0, 1600.0, order=2) * (0.075 * mod1)
    babble = bandpass(pink_noise(n, sr, rng), sr, 1800.0, 5200.0, order=2) * (0.045 * mod2)
    mono = (rush + babble) * strength
    gl, gr = stereo_pan_gains(pan)
    return np.column_stack([mono * gl, mono * gr])


def synth_cave_drone(n: int, sr: int, cfg: dict, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / sr
    strength = float(cfg.get("strength", 0.45))
    out = np.zeros((n, 2), dtype=np.float64)
    for ch in range(2):
        lfo = 0.7 + 0.3 * np.sin(2 * math.pi * (0.11 + 0.02 * ch) * t + 1.2 * ch)
        air = bandpass(brown_noise(n, sr, rng), sr, 55.0, 190.0, order=3) * (0.11 * lfo)
        hollow = bandpass(pink_noise(n, sr, rng), sr, 210.0, 390.0, order=3) * (0.03 * lfo)
        out[:, ch] = (air + hollow) * strength
    return out


def synth_room_tone(n: int, sr: int, cfg: dict, rng: np.random.Generator) -> np.ndarray:
    strength = float(cfg.get("strength", 0.25))
    out = np.zeros((n, 2), dtype=np.float64)
    for ch in range(2):
        out[:, ch] = bandpass(brown_noise(n, sr, rng), sr, 45.0, 260.0, order=2) * (0.03 * strength)
    return out


def synth_footstep(surface: str, sr: int, rng: np.random.Generator, velocity: float = 1.0) -> np.ndarray:
    dur = 0.30
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    out = np.zeros(n, dtype=np.float64)
    pitch = rng.uniform(0.90, 1.12)

    if surface == "stone":
        thump = np.sin(2 * math.pi * (95.0 * pitch) * t * np.exp(-t * 14.0)) * np.exp(-t / 0.022) * 0.45
        tap = bandpass(rng.standard_normal(n), sr, 750 * pitch, 2900 * pitch, order=3) * np.exp(-t / (0.018 / pitch)) * 0.55
        out += thump + tap
        d = int(rng.uniform(0.044, 0.062) * sr)
        tt = np.arange(n - d) / sr
        out[d:] += bandpass(rng.standard_normal(n - d), sr, 1100 * pitch, 3600 * pitch, order=2) * np.exp(-tt / 0.014) * 0.30

    elif surface == "wood":
        # Hollow resonant board thump
        body = np.sin(2 * math.pi * (140.0 * pitch) * t) * np.exp(-t / 0.035) * 0.48
        body2 = np.sin(2 * math.pi * (290.0 * pitch) * t) * np.exp(-t / 0.020) * 0.24
        knock = bandpass(rng.standard_normal(n), sr, 400 * pitch, 1400 * pitch, order=2) * np.exp(-t / 0.016) * 0.35
        out += body + body2 + knock

    elif surface == "gravel":
        out += lowpass(rng.standard_normal(n), sr, 220 * pitch) * np.exp(-t / 0.028) * 0.48
        for _ in range(24):
            g_pos = int(rng.uniform(0.002, 0.145) * sr)
            g_len = int(rng.uniform(0.004, 0.016) * sr)
            if g_pos + g_len >= n:
                continue
            gt = np.arange(g_len) / sr
            grain = bandpass(rng.standard_normal(g_len), sr, rng.uniform(1100, 2600), rng.uniform(3500, 7200), order=2)
            grain = grain / (np.max(np.abs(grain)) + 1e-8) * np.exp(-gt / rng.uniform(0.002, 0.006))
            out[g_pos : g_pos + g_len] += grain * rng.uniform(0.06, 0.20)

    elif surface == "water":
        thump = lowpass(rng.standard_normal(n), sr, 240 * pitch) * np.exp(-t / 0.035) * 0.35
        splash_env = (1.0 - np.exp(-t / 0.012)) * np.exp(-t / 0.11)
        splash = bandpass(pink_noise(n, sr, rng), sr, 900 * pitch, 6500 * pitch, order=2) * splash_env * 0.55
        out += thump + splash

    else:  # grass / default
        thump = lowpass(rng.standard_normal(n), sr, 150 * pitch) * np.exp(-t / 0.036) * 0.38
        swish_env = (1.0 - np.exp(-t / 0.018)) * np.exp(-t / 0.075)
        swish = bandpass(pink_noise(n, sr, rng), sr, 1500 * pitch, 6200 * pitch, order=2) * swish_env * 0.34
        out += thump + swish

    peak = np.max(np.abs(out)) + 1e-8
    return (out / peak) * (0.42 * velocity)


def load_wav_mono(path: Path, target_sr: int, pitch: float = 1.0) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        src_sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width {sw} in {path}")
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    eff_sr = max(8000, int(round(src_sr * pitch)))
    if eff_sr != target_sr:
        g = math.gcd(target_sr, eff_sr)
        data = resample_poly(data, target_sr // g, eff_sr // g)
    return data


def apply_reverb(stereo: np.ndarray, sr: int, preset: str, rng: np.random.Generator) -> np.ndarray:
    if preset == "none":
        return stereo
    params = {
        "outdoor": (0.35, 0.075, 2800.0, 0.14),
        "forest": (0.45, 0.095, 2500.0, 0.20),
        "room": (0.55, 0.14, 3400.0, 0.24),
        "stone": (0.85, 0.22, 4000.0, 0.30),
        "cave": (1.60, 0.45, 2200.0, 0.42),
    }
    ir_dur, tau, lp_hz, wet = params.get(preset, params["forest"])
    ir_len = int(ir_dur * sr)
    t = np.arange(ir_len, dtype=np.float64) / sr
    out = stereo.copy()
    for ch in range(2):
        ir = lowpass(rng.standard_normal(ir_len), sr, lp_hz) * np.exp(-t / tau)
        ir[: int(0.012 * sr)] = 0.0
        ir[int((0.018 + 0.003 * ch) * sr)] += 0.55
        ir[int((0.039 + 0.005 * ch) * sr)] += 0.32
        ir /= np.sqrt(np.sum(ir ** 2)) + 1e-8
        rev = fftconvolve(stereo[:, ch], ir, mode="full")[: len(stereo)]
        out[:, ch] = stereo[:, ch] * (1.0 - wet * 0.35) + rev * wet
    return out


def resolve_surface(surf_spec, t_sec: float) -> str:
    if isinstance(surf_spec, str):
        return surf_spec
    if isinstance(surf_spec, list):
        for seg in surf_spec:
            if t_sec <= float(seg.get("until", 1e9)):
                return str(seg.get("surface", "stone"))
        return str(surf_spec[-1].get("surface", "stone")) if surf_spec else "stone"
    return "stone"


def render_scene_audio(spec: dict, out_wav: Path, sample_dir: Path | None = None) -> dict:
    sr = int(spec.get("sample_rate", 48000))
    dur_s = float(spec.get("duration_sec", 10.0))
    n = int(round(dur_s * sr))
    rng = np.random.default_rng(int(spec.get("seed", 42)))

    amb_bus = np.zeros((n, 2), dtype=np.float64)
    amb_gens = {
        "wind": synth_wind,
        "campfire": synth_campfire,
        "rain": synth_rain,
        "river": synth_river,
        "cave_drone": synth_cave_drone,
        "room_tone": synth_room_tone,
    }
    for layer in spec.get("ambience", []):
        ltype = str(layer.get("type", ""))
        if ltype in amb_gens and float(layer.get("strength", 0.5)) > 0.0:
            amb_bus += amb_gens[ltype](n, sr, layer, rng)

    sfx_bus = np.zeros((n, 2), dtype=np.float64)
    num_steps = 0
    num_events = 0

    def place_mono(sig: np.ndarray, t_sec: float, pan: float, dist: float, gain: float) -> None:
        d = max(float(dist), 0.35)
        s = sig * (float(gain) / d)
        if d > 1.15:
            s = lowpass(s, sr, max(1200.0, 5600.0 / d))
        gl, gr = stereo_pan_gains(pan)
        i0 = int(round(t_sec * sr))
        if i0 >= n:
            return
        i1 = min(i0 + len(s), n)
        if i1 > i0:
            sfx_bus[i0:i1, 0] += s[: i1 - i0] * gl
            sfx_bus[i0:i1, 1] += s[: i1 - i0] * gr

    def get_footstep(surface: str, velocity: float) -> np.ndarray:
        if sample_dir and sample_dir.exists():
            cands = sorted(sample_dir.glob(f"footstep_{surface}*.wav"))
            if cands:
                pick = cands[int(rng.integers(0, len(cands)))]
                return load_wav_mono(pick, sr, pitch=float(rng.uniform(0.93, 1.07))) * velocity
        return synth_footstep(surface, sr, rng, velocity=velocity)

    # 1. Auto-scheduled walk trajectories
    for w in spec.get("walks", []):
        t_start = float(w.get("start_sec", 0.3))
        t_end = min(float(w.get("end_sec", dur_s - 0.3)), dur_s - 0.2)
        cad = max(float(w.get("cadence_sec", 0.56)), 0.20)
        pan0, pan1 = float(w.get("pan_start", 0.0)), float(w.get("pan_end", 0.0))
        d0, d1 = float(w.get("dist_start", 1.0)), float(w.get("dist_end", 1.0))
        vel_base = float(w.get("velocity", 0.95))
        surf_spec = w.get("surface", "stone")

        cur = t_start
        idx = 0
        while cur <= t_end:
            prog = (cur - t_start) / max(t_end - t_start, 1e-4)
            pan = pan0 + (pan1 - pan0) * prog
            dist = d0 + (d1 - d0) * prog
            vel = vel_base * (1.0 if idx % 2 == 0 else 0.88)
            surf = resolve_surface(surf_spec, cur)
            place_mono(get_footstep(surf, vel), cur, pan, dist, gain=1.0)
            num_steps += 1
            idx += 1
            cur += cad * float(rng.uniform(0.92, 1.08))

    # 2. Explicit one-shot events (procedural footstep or WAV sample)
    for ev in spec.get("events", []):
        t_ev = float(ev.get("t", 0.0))
        etype = str(ev.get("type", "footstep"))
        pan = float(ev.get("pan", 0.0))
        dist = float(ev.get("dist", 1.0))
        gain = float(ev.get("gain", 1.0))
        if etype == "footstep":
            sig = get_footstep(str(ev.get("surface", "stone")), velocity=gain)
            place_mono(sig, t_ev, pan, dist, gain=1.0)
            num_steps += 1
        elif etype == "sample":
            rel = Path(str(ev["file"]))
            fp = rel if rel.is_absolute() else (sample_dir / rel if sample_dir else rel)
            if fp.exists():
                sig = load_wav_mono(fp, sr, pitch=float(ev.get("pitch", 1.0)))
                place_mono(sig, t_ev, pan, dist, gain=gain)
                num_events += 1

    reverb_preset = str(spec.get("reverb", "forest"))
    mix = amb_bus + apply_reverb(sfx_bus, sr, reverb_preset, rng)

    # Smooth fade in/out
    fi = min(int(float(spec.get("fade_in_sec", 0.35)) * sr), n // 4)
    fo = min(int(float(spec.get("fade_out_sec", 0.50)) * sr), n // 4)
    if fi > 0:
        mix[:fi] *= np.linspace(0.0, 1.0, fi)[:, None]
    if fo > 0:
        mix[-fo:] *= np.linspace(1.0, 0.0, fo)[:, None]

    # Soft limiter & -1.5 dBFS peak ceiling
    mix = np.tanh(mix * 1.12)
    peak = float(np.max(np.abs(mix))) + 1e-8
    target_peak = 10 ** (-1.5 / 20.0)
    mix = mix * (target_peak / peak)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(mix * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(mix ** 2))) + 1e-12)
    report = {
        "output_wav": str(out_wav),
        "duration_sec": dur_s,
        "sample_rate": sr,
        "reverb": reverb_preset,
        "num_steps": num_steps,
        "num_sample_events": num_events,
        "rms_dbfs": round(rms_db, 1),
        "peak_dbfs": -1.5,
    }
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Render procedural + hybrid spatial ambient/footstep WAV from scene JSON.")
    ap.add_argument("--spec", type=Path, required=True, help="Scene audio spec JSON file.")
    ap.add_argument("--out", type=Path, required=True, help="Output 48kHz stereo WAV path.")
    ap.add_argument("--sample-dir", type=Path, default=None, help="Optional directory containing CC0 WAV one-shot samples.")
    args = ap.parse_args()
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    render_scene_audio(spec, args.out, sample_dir=args.sample_dir)


if __name__ == "__main__":
    main()
