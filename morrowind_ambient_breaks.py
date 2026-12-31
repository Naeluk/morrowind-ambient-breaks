#!/usr/bin/env python3
"""Cut Morrowind music into short pieces, each followed by a long ambient tail.

Needs: Python 3.8+, numpy (pip install numpy), ffmpeg on PATH.
Originals are only read, never modified.

Example:
  python morrowind_ambient_breaks.py "C:/Games/Morrowind/Data Files/Music/Explore" out/Explore
"""
import argparse
import random
import subprocess
from pathlib import Path

import numpy as np

SR = 44100
N_FFT = 32768          # about 0.74 s: larger = smoother, blurrier wash
HOP = N_FFT // 4


def decode(path):
    cmd = ["ffmpeg", "-v", "error", "-i", str(path),
           "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).copy()


def encode(path, audio, bitrate):
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ac", "2",
           "-ar", str(SR), "-i", "-", "-c:a", "libmp3lame",
           "-b:a", bitrate, str(path)]
    subprocess.run(cmd, input=audio.astype(np.float32).tobytes(), check=True)


def trim_silence(audio, threshold=0.003):
    loud = np.flatnonzero(np.abs(audio).max(axis=1) > threshold)
    return audio[loud[0]:loud[-1] + 1] if loud.size else audio[:0]


def split(audio, lo, hi):
    """Consecutive pieces of random length. A leftover shorter than lo is dropped."""
    pos = 0
    while len(audio) - pos >= int(lo * SR):
        left = len(audio) - pos
        length = left if left <= hi * SR else int(random.uniform(lo, hi) * SR)
        yield audio[pos:pos + length]
        pos += length


def fade_curve(n):
    """Smooth 0 -> 1 ramp."""
    return (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n)))[:, None].astype(np.float32)


def stretch_wash(source, length, rng, args):
    """Play the whole sample extremely slowly across `length` (paulstretch style)."""
    window = np.hanning(N_FFT).astype(np.float32)[:, None]
    if len(source) < N_FFT:
        source = np.pad(source, ((0, N_FFT - len(source)), (0, 0)))

    frames = np.array([np.abs(np.fft.rfft(source[i:i + N_FFT] * window, axis=0))
                       for i in range(0, len(source) - N_FFT + 1, HOP)],
                      dtype=np.float32)
    # Halve the loudness differences so quiet passages do not leave holes
    levels = np.linalg.norm(frames, axis=(1, 2)) + 1e-9
    frames *= np.sqrt(levels.mean() / np.maximum(levels, 0.1 * levels.mean()))[:, None, None]
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)[:, None]

    out = np.zeros((length + 2 * N_FFT, 2), dtype=np.float32)
    for start in range(0, length + N_FFT, HOP):
        progress = min(start / length, 1.0)
        # Highs: the cutoff glides down evenly in pitch terms
        cutoff = 8000 * (args.end_cutoff / 8000) ** progress
        lowpass = 1 / (1 + (freqs / cutoff) ** 4)
        # Lows: shelf below ~250 Hz rises gradually; rumble under 30 Hz is cut
        boost = 10 ** (args.bass_boost * progress / 20)
        shelf = 1 + (boost - 1) / (1 + (freqs / 250) ** 2)
        rumble = (freqs / 30) ** 4 / (1 + (freqs / 30) ** 4)
        eq = lowpass * shelf * rumble
        # Read position creeps from the start of the sample to its end
        pos = progress * (len(frames) - 1)
        i = int(pos)
        blend = pos - i
        spectrum = frames[i] * (1 - blend) + frames[min(i + 1, len(frames) - 1)] * blend
        # Deeper: copies one and two octaves down take over as time passes
        low, lower = np.zeros_like(spectrum), np.zeros_like(spectrum)
        for target, step in ((low, 2), (lower, 4)):
            part = spectrum[::step]
            target[:len(part)] = part
        level = np.linalg.norm(spectrum)
        spectrum = spectrum + (args.sub + progress) * low + progress * lower
        # Make up what the filter removes, so only the envelope sets the volume
        eq = eq * min(level / (np.linalg.norm(spectrum * eq) + 1e-9), 30)
        # Random phase per channel removes transients and widens the stereo image
        phase = np.exp(2j * np.pi * rng.random(spectrum.shape))
        grain = np.fft.irfft(spectrum * eq * phase, n=N_FFT, axis=0)
        out[start:start + N_FFT] += grain.astype(np.float32) * window
    out = out[N_FFT:N_FFT + length]

    # Match the loudness of the source material
    ref = np.sqrt(np.mean(source ** 2))
    out *= ref / (np.sqrt(np.mean(out ** 2)) + 1e-9)
    return out


def add_echoes(out, source, end, delay=0.75, repeats=8, feedback=0.65):
    """Repeat the last few seconds, each repeat quieter and duller."""
    echo = source.copy()
    for k in range(1, repeats + 1):
        echo = (echo + np.roll(echo, 12, axis=0)) * 0.5   # gentle lowpass
        start = end - len(source) + int(k * delay * SR)
        stop = min(start + len(echo), len(out))
        out[start:stop] += echo[:stop - start] * feedback ** k


def swell(n, depth_db, rng):
    """Slow, irregular volume movement, slightly different in each ear."""
    t = np.arange(n, dtype=np.float32) / SR
    periods = rng.uniform(17, 29), rng.uniform(37, 61)    # seconds
    phases = rng.uniform(0, 2 * np.pi, 2)
    channels = []
    for offset in (0.0, 0.6):
        wave = sum(w * np.sin(2 * np.pi * t / per + ph + offset)
                   for w, per, ph in zip((0.6, 0.4), periods, phases))
        channels.append(10 ** (depth_db * wave / 20))
    return np.stack(channels, axis=1).astype(np.float32)


def reverb(x, rng, seconds=5):
    """Convolve with decaying stereo noise: a large, soft hall."""
    n = int(seconds * SR)
    ir = rng.standard_normal((n, 2)) * np.exp(-6 * np.arange(n) / n)[:, None]
    ir = np.stack([np.convolve(ir[:, c], np.ones(8) / 8, "same") for c in (0, 1)], axis=1)
    ir /= np.sqrt((ir ** 2).sum(axis=0))
    size = len(x) + n
    wet = np.fft.irfft(np.fft.rfft(x, size, axis=0) * np.fft.rfft(ir, size, axis=0),
                       size, axis=0)
    return wet.astype(np.float32)


def memory_echo(piece, args, rng):
    """A short, distant fragment of the original, sometimes slowed or reversed."""
    n = min(int(rng.uniform(1.5, 3.5) * SR), len(piece))
    starts = rng.integers(0, len(piece) - n + 1, 6)
    best = max(starts, key=lambda i: np.mean(piece[i:i + n] ** 2))   # avoid quiet spots
    frag = piece[best:best + n].copy()

    kind = rng.random()
    if kind < 0.2:
        frag = frag[::-1].copy()
    elif kind < 0.45:                                  # half speed, one octave down
        t = np.arange(2 * n) / 2
        frag = np.stack([np.interp(t, np.arange(n), frag[:, c]) for c in (0, 1)],
                        axis=1).astype(np.float32)

    edge = len(frag) // 3
    frag[:edge] *= fade_curve(edge)
    frag[-edge:] *= fade_curve(edge)[::-1]
    pan = rng.uniform(0.15, 0.85) * np.pi / 2
    frag *= np.array([np.cos(pan), np.sin(pan)], dtype=np.float32)

    wet = reverb(frag, rng)
    wet[:len(frag)] += frag * 0.25                     # mostly reverb, little direct
    ref = np.sqrt(np.mean(piece ** 2))
    wet *= args.echo_level * ref / (np.sqrt(np.mean(wet[:len(frag)] ** 2)) + 1e-9)
    return wet


def darken(x, args):
    """Fixed tone for everything: fuller, deeper bass and soft, rolled-off highs."""
    size = 1 << int(np.ceil(np.log2(len(x) + SR)))
    f = np.fft.rfftfreq(size, 1 / SR)
    boost = 10 ** (args.bass / 20)
    eq = 1 + (boost - 1) / (1 + (f / 180) ** 2)              # low shelf
    eq /= np.sqrt(1 + (f / args.treble_cut) ** 4)            # 12 dB/octave cut
    eq *= (f / 30) ** 4 / (1 + (f / 30) ** 4)                # no rumble
    out = np.empty_like(x)
    for c in (0, 1):
        out[:, c] = np.fft.irfft(np.fft.rfft(x[:, c], size) * eq, size)[:len(x)]
    return out


def build(piece, args, rng):
    fade_in = int(args.fade_in * SR)
    fade_out = int(args.fade_out * SR)
    tail = int(random.uniform(args.tail_min, args.tail_max) * 60 * SR)

    dry = piece.copy()
    dry[:fade_in] *= fade_curve(fade_in)
    dry[-fade_out:] *= fade_curve(fade_out)[::-1]

    out = np.zeros((len(dry) + tail, 2), dtype=np.float32)
    out[:len(dry)] = dry

    ending = piece[-int(6 * SR):]
    echo_source = ending.copy()
    echo_source[:SR] *= fade_curve(SR)
    echo_source[-SR:] *= fade_curve(SR)[::-1]
    add_echoes(out, echo_source, len(dry))

    # The wash rises while the music fades, then sinks into silence
    start = len(dry) - fade_out
    wash_len = fade_out + tail          # the drone lasts until the file ends
    wash = stretch_wash(piece, wash_len, rng, args) * args.wash_level
    wash[:fade_out] *= fade_curve(fade_out)
    p = np.linspace(0, 1, wash_len - fade_out, dtype=np.float32)[:, None]
    wash[fade_out:] *= 10 ** (-args.drop * p / 20)
    # Ease the swell in over 15 s so it does not jump during the crossfade
    ramp = np.clip((np.arange(wash_len) - fade_out) / (15 * SR), 0, 1)
    wash *= 1 + (swell(wash_len, args.swell, rng) - 1) * ramp[:, None].astype(np.float32)
    closing = int(8 * SR)               # short fade so the next track starts cleanly
    wash[-closing:] *= fade_curve(closing)[::-1]
    out[start:start + wash_len] += wash

    # Sparse fragments at irregular gaps, growing fainter with the ambience
    at = len(dry) + int(rng.uniform(8, 20) * SR)
    while args.echo_level > 0 and at < start + wash_len:
        p_now = (at - len(dry)) / (start + wash_len - len(dry))
        gain = 10 ** (-24 * p_now / 20) * np.cos(p_now * np.pi / 2)
        frag = memory_echo(piece, args, rng) * gain
        stop = min(at + len(frag), start + wash_len)
        frag = frag[:stop - at]
        release = min(SR, len(frag))
        frag[-release:] *= fade_curve(release)[::-1]
        out[at:stop] += frag
        at += int(rng.uniform(args.gap_min, args.gap_max) * SR)

    # Darken, then keep the music part about as loud as before
    before = np.sqrt(np.mean(out[:len(dry)] ** 2))
    out = darken(out, args)
    out *= before / (np.sqrt(np.mean(out[:len(dry)] ** 2)) + 1e-9)

    peak = np.abs(out).max()
    if peak > 0.98:
        out *= 0.98 / peak
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", type=Path, help="folder with original mp3s")
    ap.add_argument("output", type=Path, help="folder for new mp3s")
    ap.add_argument("--min", type=float, default=15, help="shortest piece, seconds")
    ap.add_argument("--max", type=float, default=30, help="longest piece, seconds")
    ap.add_argument("--fade-in", type=float, default=3)
    ap.add_argument("--fade-out", type=float, default=5)
    ap.add_argument("--tail-min", type=float, default=2, help="minutes")
    ap.add_argument("--tail-max", type=float, default=8, help="minutes")
    ap.add_argument("--drop", type=float, default=18,
                    help="how many dB the drone sinks by the end")
    ap.add_argument("--wash-level", type=float, default=0.35)
    ap.add_argument("--end-cutoff", type=float, default=80,
                    help="treble cutoff in Hz at the end of the ambience")
    ap.add_argument("--bass-boost", type=float, default=4,
                    help="low boost in dB reached at the end of the ambience")
    ap.add_argument("--swell", type=float, default=4,
                    help="volume movement in +/- dB, 0 to disable")
    ap.add_argument("--echo-level", type=float, default=0.6,
                    help="loudness of the scattered fragments, 0 to disable")
    ap.add_argument("--gap-min", type=float, default=20,
                    help="shortest gap between fragments, seconds")
    ap.add_argument("--gap-max", type=float, default=50,
                    help="longest gap between fragments, seconds")
    ap.add_argument("--bass", type=float, default=8,
                    help="low boost in dB for the whole file")
    ap.add_argument("--treble-cut", type=float, default=2500,
                    help="highs above this Hz are turned down; lower = darker")
    ap.add_argument("--sub", type=float, default=0.6,
                    help="amount of octave-down layer in the ambience")
    ap.add_argument("--bitrate", default="128k")
    ap.add_argument("--limit", type=int, help="max pieces per track (for testing)")
    ap.add_argument("--seed", type=int)
    args = ap.parse_args()

    if args.input.resolve() == args.output.resolve():
        ap.error("output folder must differ from input folder")
    if max(args.fade_in, args.fade_out) > args.min:
        ap.error("fades must not be longer than --min")

    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)

    tracks = sorted(f for f in args.input.iterdir() if f.suffix.lower() == ".mp3")
    if not tracks:
        ap.error(f"no mp3 files in {args.input}")

    for track in tracks:
        print(track.name)
        try:
            audio = trim_silence(decode(track))
            for i, piece in enumerate(split(audio, args.min, args.max), 1):
                if args.limit and i > args.limit:
                    break
                result = build(piece, args, rng)
                name = f"{track.stem}_{i:02d}.mp3"
                encode(args.output / name, result, args.bitrate)
                print(f"  {name}  {len(piece) / SR:.0f}s music, "
                      f"{len(result) / SR / 60:.1f} min total")
        except subprocess.CalledProcessError as err:
            print(f"  skipped, ffmpeg failed: {err}")


if __name__ == "__main__":
    main()
