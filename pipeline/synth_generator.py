"""Synthetic chord WAV generator using additive synthesis."""
import numpy as np
import soundfile as sf
from config import (
    SAMPLE_RATE, REAL_DATA_DIR, SYNTH_DATA_DIR, SYNTH_DURATION_RATIO
)

CHORD_INTERVALS = {
    # Triads
    "": [0, 4, 7],                   # 1  Major
    "m": [0, 3, 7],                  # 2  Minor
    "dim": [0, 3, 6],               # 7  Diminished
    "aug": [0, 4, 8],               # 31 Augmented
    "5": [0, 7],                     # 11 Power chord
    # Suspended
    "sus2": [0, 2, 7],              # 12 Suspended 2
    "sus4": [0, 5, 7],              # 13 Suspended 4
    # Sixths
    "6": [0, 4, 7, 9],              # 9  Major 6
    "m6": [0, 3, 7, 9],             # 10 Minor 6
    "69": [0, 4, 7, 9, 14],         # 23 Six-nine
    # Sevenths
    "7": [0, 4, 7, 10],             # 3  Dominant 7
    "m7": [0, 3, 7, 10],            # 4  Minor 7
    "maj7": [0, 4, 7, 11],          # 5  Major 7
    "m7b5": [0, 3, 6, 10],          # 6  Half-diminished
    "dim7": [0, 3, 6, 9],           # 8  Fully diminished 7
    "mmaj7": [0, 3, 7, 11],         # 21 Minor-major 7
    "7sus4": [0, 5, 7, 10],         # 28 Dominant 7 sus4
    # Add chords
    "add9": [0, 4, 7, 14],          # 14 Add 9
    "madd9": [0, 3, 7, 14],         # 15 Minor add 9
    "add11": [0, 4, 5, 7],          # 27 Add 11
    # Ninths
    "9": [0, 4, 7, 10, 14],         # 16 Dominant 9
    "m9": [0, 3, 7, 10, 14],        # 17 Minor 9
    "maj9": [0, 4, 7, 11, 14],      # 18 Major 9
    "7b9": [0, 4, 7, 10, 13],       # 19 Dominant 7 flat 9
    "7#9": [0, 4, 7, 10, 15],       # 20 Dominant 7 sharp 9
    # Extensions
    "13": [0, 4, 7, 10, 14, 21],    # 22 Dominant 13
    "7#11": [0, 4, 7, 10, 18],      # 29 Dominant 7 sharp 11
    "maj7#11": [0, 4, 7, 11, 18],   # 30 Major 7 sharp 11
    "7b13": [0, 4, 7, 10, 20],      # 26 Dominant 7 flat 13
    "m7b13": [0, 3, 7, 10, 20],     # 25 Minor 7 flat 13
    "maj7add13": [0, 4, 7, 11, 21], # 24 Major 7 add 13
}

ROOT_MIDI = {
    "C": 48, "C#": 49, "Db": 49, "D": 50, "D#": 51, "Eb": 51,
    "E": 52, "F": 53, "F#": 54, "Gb": 54, "G": 55, "G#": 56,
    "Ab": 56, "A": 57, "A#": 58, "Bb": 58, "B": 59,
}


def midi_to_freq(midi_note):
    return 440.0 * (2.0 ** ((midi_note - 69) / 12.0))


def parse_chord_name(chord_name):
    if len(chord_name) >= 2 and chord_name[1] in ('#', 'b') and chord_name[0].isupper():
        return chord_name[:2], chord_name[2:]
    return chord_name[0], chord_name[1:]


def generate_guitar_tone(freq, duration, sr, velocity=0.8):
    t = np.arange(int(sr * duration)) / sr
    n_harmonics = 12
    signal = np.zeros_like(t)
    for h in range(1, n_harmonics + 1):
        harmonic_freq = freq * h
        if harmonic_freq > sr / 2:
            break
        amp = velocity / (h ** 1.5)
        detune = 1.0 + 0.0001 * h * h
        signal += amp * np.sin(2 * np.pi * harmonic_freq * detune * t)

    attack = int(0.005 * sr)
    decay = int(0.1 * sr)
    sustain_level = 0.4
    release = int(0.3 * sr)

    envelope = np.ones_like(t)
    if attack > 0:
        envelope[:attack] = np.linspace(0, 1, attack)
    decay_end = attack + decay
    if decay_end < len(t):
        envelope[attack:decay_end] = np.linspace(1, sustain_level, decay)
    if decay_end < len(t):
        sustain_t = np.arange(len(t) - decay_end) / sr
        envelope[decay_end:] = sustain_level * np.exp(-2.0 * sustain_t)
    if release < len(t):
        envelope[-release:] *= np.linspace(1, 0, release)

    return signal * envelope


def generate_chord_wav(chord_name, duration, output_path, velocity=0.8):
    root, suffix = parse_chord_name(chord_name)
    if root not in ROOT_MIDI:
        print(f"  Warning: Unknown root '{root}' in '{chord_name}', skipping")
        return False
    if suffix not in CHORD_INTERVALS:
        print(f"  Warning: Unknown chord type '{suffix}' in '{chord_name}', skipping")
        return False

    root_midi = ROOT_MIDI[root]
    intervals = CHORD_INTERVALS[suffix]
    freqs = [midi_to_freq(root_midi + iv) for iv in intervals]

    signal = np.zeros(int(SAMPLE_RATE * duration))
    for freq in freqs:
        tone = generate_guitar_tone(freq, duration, SAMPLE_RATE, velocity)
        if len(tone) < len(signal):
            signal[:len(tone)] += tone
        else:
            signal += tone[:len(signal)]

    peak = np.max(np.abs(signal))
    if peak > 0:
        signal = signal / peak * 0.9 * velocity

    sf.write(str(output_path), signal.astype(np.float32), SAMPLE_RATE)
    return True


def get_avg_real_duration(chord_name):
    chord_dir = REAL_DATA_DIR / chord_name
    durations = []
    if chord_dir.exists():
        for wav_path in chord_dir.glob("*.wav"):
            try:
                info = sf.info(str(wav_path))
                durations.append(info.duration)
            except Exception:
                continue
    return np.mean(durations) if durations else 1.2


def compute_synth_target(chord_name):
    """Synth file count = ceil(real_file_count / 3). Minimum 3."""
    chord_dir = REAL_DATA_DIR / chord_name
    if not chord_dir.exists():
        return 3
    n_real = len(list(chord_dir.glob("*.wav")))
    return max(3, int(np.ceil(n_real * SYNTH_DURATION_RATIO)))


def generate_missing_synthetic_data():
    """Generate synthetic data for all chord classes. Scales to 1/3 of real data."""
    SYNTH_DATA_DIR.mkdir(parents=True, exist_ok=True)

    chord_dirs = sorted([d for d in REAL_DATA_DIR.iterdir() if d.is_dir()])
    print(f"\nSynthetic Data Generation")
    print(f"{'='*60}")
    print(f"  Rule: synth count = 1/3 of real count per chord (min 3)")

    generated_count = 0
    skipped_count = 0

    for chord_dir in chord_dirs:
        chord_name = chord_dir.name
        synth_chord_dir = SYNTH_DATA_DIR / chord_name
        synth_chord_dir.mkdir(parents=True, exist_ok=True)

        target = compute_synth_target(chord_name)
        existing = list(synth_chord_dir.glob("*.wav"))
        needed = target - len(existing)

        if needed <= 0:
            skipped_count += 1
            continue

        avg_dur = get_avg_real_duration(chord_name)
        synth_dur = avg_dur * SYNTH_DURATION_RATIO

        velocities = np.linspace(0.4, 1.0, max(target, 3))
        start_idx = len(existing)
        chord_generated = 0
        for i in range(needed):
            idx = start_idx + i
            filename = f"{chord_name}_synth_{idx:02d}.wav"
            output_path = synth_chord_dir / filename
            vel = velocities[idx % len(velocities)]
            if generate_chord_wav(chord_name, synth_dur, output_path, velocity=vel):
                chord_generated += 1

        if chord_generated > 0:
            print(f"  {chord_name:15s}: {len(existing)}->{len(existing)+chord_generated} files "
                  f"(target {target}, {synth_dur:.1f}s each)")
            generated_count += chord_generated

    print(f"\n  Generated: {generated_count} | Up-to-date: {skipped_count}")
    print(f"{'='*60}\n")
