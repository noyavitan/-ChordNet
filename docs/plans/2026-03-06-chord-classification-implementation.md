# Chord Classification Pipeline — Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a complete Python pipeline that trains a 1D CNN on raw guitar audio, exports to ONNX, and runs real-time chord classification — all from a single command.

**Architecture:** 1D CNN with residual blocks (~150K params) operating on 4096 raw audio samples. Folder-based class discovery from `ChordsRealData/`. Synthetic data auto-generation. ONNX export with metadata JSON for C++ JUCE integration.

**Tech Stack:** Python 3.11, PyTorch, torchaudio, onnxruntime, sounddevice, numpy, tqdm, soundfile

---

### Task 1: Project scaffolding and Python environment

**Files:**
- Create: `pipeline/requirements.txt`
- Create: `pipeline/config.py`
- Create: `pipeline/setup_env.sh`

**Step 1: Create requirements.txt**

```
torch>=2.1.0
torchaudio>=2.1.0
numpy>=1.24.0
soundfile>=0.12.0
onnx>=1.14.0
onnxruntime>=1.16.0
sounddevice>=0.4.6
tqdm>=4.65.0
tabulate>=0.9.0
```

**Step 2: Create config.py**

```python
import os
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
REAL_DATA_DIR = PROJECT_ROOT / "ChordsRealData"
SYNTH_DATA_DIR = PROJECT_ROOT / "ChordsSyntheticData"
MODELS_DIR = PROJECT_ROOT / "models"

# Audio
SAMPLE_RATE = 44100
WINDOW_SIZE = 4096
HOP_SIZE = 2048

# Synthetic
SYNTH_FILES_PER_CHORD = 7
SYNTH_DURATION_RATIO = 1 / 3  # relative to avg real data duration

# Training
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
MIN_LR = 1e-5
MAX_EPOCHS = 200
EARLY_STOP_PATIENCE = 20
LABEL_SMOOTHING = 0.1
MIXUP_ALPHA = 0.3
DROPOUT = 0.3

# Augmentation
AUG_GAIN_DB = 3.0
AUG_NOISE_SNR_MIN = 30.0
AUG_NOISE_SNR_MAX = 50.0
AUG_TIME_SHIFT_SAMPLES = 50

# Real-time
GATE_THRESHOLD_DB = -60.0

# Train/test split
TEST_RATIO = 0.2
```

**Step 3: Create setup_env.sh**

```bash
#!/bin/bash
set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"

if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment with Python 3.11..."
    python3.11 -m venv "$VENV_DIR"
fi

source "$VENV_DIR/bin/activate"
pip install --upgrade pip -q
pip install -r "$SCRIPT_DIR/requirements.txt" -q
echo "Environment ready."
```

**Step 4: Verify environment**

Run: `cd /Users/noyavitan/Desktop/ChordClassification/pipeline && bash setup_env.sh`
Expected: venv created, all packages installed without errors.

**Step 5: Commit**

```bash
git add pipeline/requirements.txt pipeline/config.py pipeline/setup_env.sh
git commit -m "feat: add project scaffolding, config, and environment setup"
```

---

### Task 2: Synthetic chord data generator

**Files:**
- Create: `pipeline/synth_generator.py`

**Step 1: Create synth_generator.py**

This module generates synthetic guitar-like chord WAVs using additive synthesis. For each chord type found in `ChordsRealData/`, it:
1. Looks up the MIDI notes for that chord (chord name -> note list)
2. Generates each note as fundamental + harmonics with guitar-like ADSR envelope
3. Sums notes, normalizes, varies velocity across 7 files
4. Saves to `ChordsSyntheticData/<chord_name>/`

Key implementation details:

```python
"""Synthetic chord WAV generator using additive synthesis."""
import numpy as np
import soundfile as sf
from pathlib import Path
from config import (
    SAMPLE_RATE, REAL_DATA_DIR, SYNTH_DATA_DIR,
    SYNTH_FILES_PER_CHORD, SYNTH_DURATION_RATIO
)

# Chord definitions: chord suffix -> intervals in semitones from root
CHORD_INTERVALS = {
    "": [0, 4, 7],                    # major triad
    "m": [0, 3, 7],                   # minor triad
    "7": [0, 4, 7, 10],              # dominant 7th
    "m7": [0, 3, 7, 10],             # minor 7th
    "maj7": [0, 4, 7, 11],           # major 7th
    "m7b5": [0, 3, 6, 10],           # half-diminished
    "dim": [0, 3, 6],                # diminished triad
    "aug": [0, 4, 8],                # augmented triad
    "sus4": [0, 5, 7],               # suspended 4th
    "6": [0, 4, 7, 9],               # major 6th
    "9": [0, 4, 7, 10, 14],          # dominant 9th
    "m79": [0, 3, 7, 10, 14],        # minor 9 (written as m79)
    "79": [0, 4, 7, 10, 14],         # dominant 9 (written as 79)
    "11": [0, 4, 7, 10, 14, 17],     # 11th
    "13": [0, 4, 7, 10, 14, 21],     # 13th
    "7b9": [0, 4, 7, 10, 13],        # 7 flat 9
    "7#9": [0, 4, 7, 10, 15],        # 7 sharp 9
    "maj711": [0, 4, 7, 11, 14, 17], # maj7#11
    "minmajor7": [0, 3, 7, 11],      # minor-major 7
    "Pow": [0, 7],                    # power chord
}

# Root note MIDI numbers (C3 = 48 for guitar voicing)
ROOT_MIDI = {
    "C": 48, "Db": 49, "D": 50, "Eb": 51, "E": 52, "F": 53,
    "Gb": 54, "G": 55, "Ab": 56, "A": 57, "Bb": 58, "B": 59,
    "C#": 49, "D#": 51, "F#": 54, "G#": 56, "A#": 58,
}


def midi_to_freq(midi_note):
    return 440.0 * (2.0 ** ((midi_note - 69) / 12.0))


def parse_chord_name(chord_name):
    """Parse chord name into root note and chord type suffix."""
    # Try 2-char roots first (e.g., C#, Db)
    if len(chord_name) >= 2 and chord_name[1] in ('#', 'b') and chord_name[0].isupper():
        root = chord_name[:2]
        suffix = chord_name[2:]
    else:
        root = chord_name[0]
        suffix = chord_name[1:]

    # Handle special case: "Pow" suffix starts with uppercase
    # "CPow" -> root="C", suffix="Pow"
    # Already handled since root="C" and suffix="Pow"
    return root, suffix


def generate_guitar_tone(freq, duration, sr, velocity=0.8):
    """Generate a single guitar-like tone using additive synthesis."""
    t = np.arange(int(sr * duration)) / sr

    # Guitar harmonic profile (relative amplitudes decay with harmonic number)
    n_harmonics = 12
    signal = np.zeros_like(t)
    for h in range(1, n_harmonics + 1):
        harmonic_freq = freq * h
        if harmonic_freq > sr / 2:
            break
        amp = velocity / (h ** 1.5)  # guitar-like rolloff
        # Slight inharmonicity for realism
        detune = 1.0 + 0.0001 * h * h
        signal += amp * np.sin(2 * np.pi * harmonic_freq * detune * t)

    # ADSR envelope: fast attack, slow decay (guitar-like)
    attack = int(0.005 * sr)   # 5ms attack
    decay = int(0.1 * sr)      # 100ms decay
    sustain_level = 0.4
    release = int(0.3 * sr)    # 300ms release

    envelope = np.ones_like(t)
    # Attack
    if attack > 0:
        envelope[:attack] = np.linspace(0, 1, attack)
    # Decay
    decay_end = attack + decay
    if decay_end < len(t):
        envelope[attack:decay_end] = np.linspace(1, sustain_level, decay)
    # Sustain with slow exponential decay
    if decay_end < len(t):
        sustain_t = np.arange(len(t) - decay_end) / sr
        envelope[decay_end:] = sustain_level * np.exp(-2.0 * sustain_t)
    # Release ramp at end
    if release < len(t):
        envelope[-release:] *= np.linspace(1, 0, release)

    return signal * envelope


def generate_chord_wav(chord_name, duration, output_path, velocity=0.8):
    """Generate a synthetic chord WAV file."""
    root, suffix = parse_chord_name(chord_name)

    if root not in ROOT_MIDI:
        print(f"  Warning: Unknown root '{root}' in chord '{chord_name}', skipping")
        return False
    if suffix not in CHORD_INTERVALS:
        print(f"  Warning: Unknown chord type '{suffix}' in chord '{chord_name}', skipping")
        return False

    root_midi = ROOT_MIDI[root]
    intervals = CHORD_INTERVALS[suffix]
    freqs = [midi_to_freq(root_midi + iv) for iv in intervals]

    # Sum all notes
    signal = np.zeros(int(SAMPLE_RATE * duration))
    for freq in freqs:
        tone = generate_guitar_tone(freq, duration, SAMPLE_RATE, velocity)
        if len(tone) < len(signal):
            signal[:len(tone)] += tone
        else:
            signal += tone[:len(signal)]

    # Normalize
    peak = np.max(np.abs(signal))
    if peak > 0:
        signal = signal / peak * 0.9 * velocity

    sf.write(str(output_path), signal.astype(np.float32), SAMPLE_RATE)
    return True


def get_avg_real_duration(chord_name):
    """Get average duration of real WAV files for a chord."""
    chord_dir = REAL_DATA_DIR / chord_name
    durations = []
    for wav_path in chord_dir.glob("*.wav"):
        try:
            info = sf.info(str(wav_path))
            durations.append(info.duration)
        except Exception:
            continue
    return np.mean(durations) if durations else 3.0


def generate_missing_synthetic_data():
    """Scan real data folders and generate synthetic data where missing."""
    SYNTH_DATA_DIR.mkdir(parents=True, exist_ok=True)

    chord_dirs = sorted([d for d in REAL_DATA_DIR.iterdir() if d.is_dir()])
    print(f"\nSynthetic Data Generation")
    print(f"{'='*50}")

    for chord_dir in chord_dirs:
        chord_name = chord_dir.name
        synth_chord_dir = SYNTH_DATA_DIR / chord_name
        synth_chord_dir.mkdir(parents=True, exist_ok=True)

        existing = list(synth_chord_dir.glob("*.wav"))
        needed = SYNTH_FILES_PER_CHORD - len(existing)

        if needed <= 0:
            print(f"  {chord_name}: {len(existing)} synthetic files exist, skipping")
            continue

        avg_dur = get_avg_real_duration(chord_name)
        synth_dur = avg_dur * SYNTH_DURATION_RATIO

        print(f"  {chord_name}: generating {needed} files ({synth_dur:.1f}s each)")

        velocities = np.linspace(0.4, 1.0, SYNTH_FILES_PER_CHORD)
        start_idx = len(existing)
        for i in range(needed):
            idx = start_idx + i
            filename = f"{chord_name}_synth_{idx:02d}.wav"
            output_path = synth_chord_dir / filename
            vel = velocities[idx % len(velocities)]
            generate_chord_wav(chord_name, synth_dur, output_path, velocity=vel)

    print(f"{'='*50}\n")
```

**Step 2: Test synthetic generation**

Run: `cd /Users/noyavitan/Desktop/ChordClassification/pipeline && source .venv/bin/activate && python -c "from synth_generator import generate_missing_synthetic_data; generate_missing_synthetic_data()"`
Expected: Creates `ChordsSyntheticData/` subfolders with 7 WAV files each, prints summary.

**Step 3: Verify output files**

Run: `ls -la ../ChordsSyntheticData/C/ && python -c "import soundfile as sf; info = sf.info('../ChordsSyntheticData/C/C_synth_00.wav'); print(f'{info.samplerate}Hz, {info.duration:.2f}s, {info.channels}ch')"`
Expected: 7 files, 44100Hz, ~1.2s, 1ch

**Step 4: Commit**

```bash
git add pipeline/synth_generator.py
git commit -m "feat: add synthetic chord WAV generator with additive synthesis"
```

---

### Task 3: Data loader with windowing, splitting, and augmentation

**Files:**
- Create: `pipeline/data_loader.py`

**Step 1: Create data_loader.py**

```python
"""Load, window, split, and augment chord audio data."""
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from collections import Counter
from tabulate import tabulate
from config import (
    SAMPLE_RATE, WINDOW_SIZE, HOP_SIZE, REAL_DATA_DIR, SYNTH_DATA_DIR,
    TEST_RATIO, BATCH_SIZE, AUG_GAIN_DB, AUG_NOISE_SNR_MIN,
    AUG_NOISE_SNR_MAX, AUG_TIME_SHIFT_SAMPLES, MIXUP_ALPHA
)


def discover_classes():
    """Discover chord classes from real data folder names."""
    dirs = sorted([d.name for d in REAL_DATA_DIR.iterdir() if d.is_dir()])
    label_to_idx = {name: i for i, name in enumerate(dirs)}
    return dirs, label_to_idx


def load_and_window(wav_path, window_size, hop_size):
    """Load a WAV file, normalize, and slice into windows."""
    audio, sr = sf.read(str(wav_path), dtype='float32')
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    # Peak normalize
    peak = np.max(np.abs(audio))
    if peak > 1e-6:
        audio = audio / peak

    windows = []
    for start in range(0, len(audio) - window_size + 1, hop_size):
        window = audio[start:start + window_size]
        windows.append(window)
    return windows


def load_dataset_from_dir(data_dir, label_to_idx):
    """Load all WAVs from a directory tree, return windows and labels."""
    all_windows = []
    all_labels = []

    for chord_name, idx in label_to_idx.items():
        chord_dir = data_dir / chord_name
        if not chord_dir.exists():
            continue
        for wav_path in sorted(chord_dir.glob("*.wav")):
            windows = load_and_window(wav_path, WINDOW_SIZE, HOP_SIZE)
            all_windows.extend(windows)
            all_labels.extend([idx] * len(windows))

    return np.array(all_windows, dtype=np.float32), np.array(all_labels, dtype=np.int64)


def stratified_split(windows, labels, test_ratio, seed=42):
    """Split data into train/test maintaining class proportions."""
    rng = np.random.RandomState(seed)
    train_idx, test_idx = [], []
    for cls in np.unique(labels):
        cls_indices = np.where(labels == cls)[0]
        rng.shuffle(cls_indices)
        n_test = max(1, int(len(cls_indices) * test_ratio))
        test_idx.extend(cls_indices[:n_test])
        train_idx.extend(cls_indices[n_test:])
    return (windows[train_idx], labels[train_idx],
            windows[test_idx], labels[test_idx])


def compute_class_weights(labels, n_classes):
    """Compute inverse frequency weights for class-weighted loss."""
    counts = np.bincount(labels, minlength=n_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = 1.0 / counts
    weights = weights / weights.sum() * n_classes
    return torch.FloatTensor(weights)


class ChordDataset(Dataset):
    def __init__(self, windows, labels, augment=False):
        self.windows = torch.FloatTensor(windows).unsqueeze(1)  # [N, 1, 4096]
        self.labels = torch.LongTensor(labels)
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = self.windows[idx].clone()
        y = self.labels[idx]
        if self.augment:
            x = self._apply_augmentations(x)
        return x, y

    def _apply_augmentations(self, x):
        # Gain variation +/- 3dB
        gain_db = (torch.rand(1).item() * 2 - 1) * AUG_GAIN_DB
        x = x * (10 ** (gain_db / 20))

        # Additive noise
        snr_db = AUG_NOISE_SNR_MIN + torch.rand(1).item() * (AUG_NOISE_SNR_MAX - AUG_NOISE_SNR_MIN)
        signal_power = x.pow(2).mean()
        noise_power = signal_power / (10 ** (snr_db / 10))
        noise = torch.randn_like(x) * noise_power.sqrt()
        x = x + noise

        # Time shift
        shift = int((torch.rand(1).item() * 2 - 1) * AUG_TIME_SHIFT_SAMPLES)
        if shift != 0:
            x = torch.roll(x, shift, dims=-1)

        return x


def print_data_summary(class_names, real_train_labels, real_test_labels,
                       synth_train_labels, synth_test_labels):
    """Print a detailed data split summary table."""
    print(f"\nData Summary")
    print(f"{'='*70}")

    headers = ["Class", "Real Train", "Real Test", "Synth Train", "Synth Test", "Total"]
    rows = []
    rt_counts = Counter(real_train_labels.tolist())
    re_counts = Counter(real_test_labels.tolist())
    st_counts = Counter(synth_train_labels.tolist())
    se_counts = Counter(synth_test_labels.tolist())

    for i, name in enumerate(class_names):
        rt = rt_counts.get(i, 0)
        re = re_counts.get(i, 0)
        st = st_counts.get(i, 0)
        se = se_counts.get(i, 0)
        rows.append([name, rt, re, st, se, rt + re + st + se])

    totals = ["TOTAL"] + [sum(r[i] for r in rows) for i in range(1, 6)]
    rows.append(totals)

    print(tabulate(rows, headers=headers, tablefmt="grid"))
    print(f"{'='*70}\n")


def prepare_data():
    """Full data preparation pipeline. Returns loaders, class info, weights."""
    class_names, label_to_idx = discover_classes()
    n_classes = len(class_names)
    print(f"Discovered {n_classes} chord classes: {class_names}")

    # Load real and synthetic data
    real_windows, real_labels = load_dataset_from_dir(REAL_DATA_DIR, label_to_idx)
    synth_windows, synth_labels = load_dataset_from_dir(SYNTH_DATA_DIR, label_to_idx)

    # Split independently
    real_train_w, real_train_l, real_test_w, real_test_l = stratified_split(
        real_windows, real_labels, TEST_RATIO)
    synth_train_w, synth_train_l, synth_test_w, synth_test_l = stratified_split(
        synth_windows, synth_labels, TEST_RATIO)

    # Print summary
    print_data_summary(class_names, real_train_l, real_test_l,
                       synth_train_l, synth_test_l)

    # Merge
    train_windows = np.concatenate([real_train_w, synth_train_w])
    train_labels = np.concatenate([real_train_l, synth_train_l])
    test_windows = np.concatenate([real_test_w, synth_test_w])
    test_labels = np.concatenate([real_test_l, synth_test_l])

    # Shuffle training data
    rng = np.random.RandomState(42)
    perm = rng.permutation(len(train_labels))
    train_windows = train_windows[perm]
    train_labels = train_labels[perm]

    # Class weights
    class_weights = compute_class_weights(train_labels, n_classes)

    # Create datasets and loaders
    train_dataset = ChordDataset(train_windows, train_labels, augment=True)
    test_dataset = ChordDataset(test_windows, test_labels, augment=False)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              drop_last=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             drop_last=False, num_workers=0)

    return train_loader, test_loader, class_names, label_to_idx, class_weights, n_classes
```

**Step 2: Test data loading**

Run: `cd /Users/noyavitan/Desktop/ChordClassification/pipeline && source .venv/bin/activate && python -c "from data_loader import prepare_data; prepare_data()"`
Expected: Prints class discovery, data summary table with train/test split counts per class.

**Step 3: Commit**

```bash
git add pipeline/data_loader.py
git commit -m "feat: add data loader with windowing, stratified split, and augmentation"
```

---

### Task 4: 1D CNN model with residual blocks

**Files:**
- Create: `pipeline/model.py`

**Step 1: Create model.py**

```python
"""1D CNN with residual blocks for chord classification."""
import torch
import torch.nn as nn
from tabulate import tabulate


class ResBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        # Skip connection with 1x1 conv if channel dimensions differ
        self.skip = (nn.Conv1d(in_channels, out_channels, 1)
                     if in_channels != out_channels else nn.Identity())

    def forward(self, x):
        identity = self.skip(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + identity)
        return out


class ChordCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.n_classes = n_classes

        self.input_conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=64, stride=2, padding=31),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
        )

        self.res_blocks = nn.Sequential(
            ResBlock1D(32, 64, kernel_size=16),
            nn.MaxPool1d(2),
            ResBlock1D(64, 128, kernel_size=8),
            nn.MaxPool1d(2),
            ResBlock1D(128, 256, kernel_size=4),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        x = self.input_conv(x)
        x = self.res_blocks(x)
        x = self.classifier(x)
        return x


def print_model_summary(model):
    """Print model architecture as a nice table."""
    print(f"\nModel Architecture")
    print(f"{'='*70}")

    headers = ["Layer", "Type", "Output Shape", "Parameters"]
    rows = []
    total_params = 0

    # Run a dummy forward pass to get shapes
    x = torch.randn(1, 1, 4096)
    hooks = []
    shapes = {}

    def make_hook(name):
        def hook(module, input, output):
            if isinstance(output, torch.Tensor):
                shapes[name] = list(output.shape)
        return hook

    for name, module in model.named_modules():
        if name and not any(isinstance(module, t) for t in [nn.Sequential, ChordCNN]):
            hooks.append(module.register_forward_hook(make_hook(name)))

    with torch.no_grad():
        model(x)

    for h in hooks:
        h.remove()

    for name, module in model.named_modules():
        if name and not any(isinstance(module, t) for t in [nn.Sequential, ChordCNN]):
            n_params = sum(p.numel() for p in module.parameters())
            total_params += n_params
            shape_str = str(shapes.get(name, "—"))
            type_str = module.__class__.__name__
            rows.append([name, type_str, shape_str, f"{n_params:,}" if n_params > 0 else "—"])

    print(tabulate(rows, headers=headers, tablefmt="grid"))
    print(f"\nTotal trainable parameters: {total_params:,}")
    print(f"{'='*70}\n")
```

**Step 2: Test model creation and summary**

Run: `cd /Users/noyavitan/Desktop/ChordClassification/pipeline && source .venv/bin/activate && python -c "from model import ChordCNN, print_model_summary; m = ChordCNN(20); print_model_summary(m)"`
Expected: Prints architecture table with layer names, shapes, and parameter counts. Total ~150K params.

**Step 3: Test forward pass timing**

Run: `python -c "
import torch, time
from model import ChordCNN
m = ChordCNN(20)
m.eval()
x = torch.randn(1, 1, 4096)
# Warmup
for _ in range(10): m(x)
# Benchmark
t0 = time.perf_counter()
for _ in range(100): m(x)
t1 = time.perf_counter()
print(f'Avg inference: {(t1-t0)/100*1000:.2f}ms')
"`
Expected: Avg inference < 10ms

**Step 4: Commit**

```bash
git add pipeline/model.py
git commit -m "feat: add 1D CNN model with residual blocks"
```

---

### Task 5: ONNX export with metadata

**Files:**
- Create: `pipeline/export.py`

**Step 1: Create export.py**

```python
"""Export trained model to ONNX with companion metadata JSON."""
import json
import torch
from pathlib import Path
from config import SAMPLE_RATE, WINDOW_SIZE, GATE_THRESHOLD_DB, MODELS_DIR


def export_onnx(model, class_names, label_to_idx):
    """Export model to ONNX and save metadata JSON."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    model.eval()
    dummy_input = torch.randn(1, 1, WINDOW_SIZE)

    onnx_path = MODELS_DIR / "chord_classifier.onnx"
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["audio_input"],
        output_names=["chord_logits"],
        dynamic_axes={
            "audio_input": {0: "batch_size"},
            "chord_logits": {0: "batch_size"},
        },
    )

    # Metadata
    metadata = {
        "sample_rate": SAMPLE_RATE,
        "window_size": WINDOW_SIZE,
        "normalization": "peak",
        "gate_threshold_db": GATE_THRESHOLD_DB,
        "n_classes": len(class_names),
        "labels": class_names,
        "label_to_index": label_to_idx,
    }
    meta_path = MODELS_DIR / "model_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nONNX model saved to: {onnx_path}")
    print(f"Metadata saved to: {meta_path}")
    print(f"Model size: {onnx_path.stat().st_size / 1024:.1f} KB")

    # Validate with onnxruntime
    import onnxruntime as ort
    import numpy as np
    sess = ort.InferenceSession(str(onnx_path))
    test_input = np.random.randn(1, 1, WINDOW_SIZE).astype(np.float32)
    result = sess.run(None, {"audio_input": test_input})
    print(f"ONNX validation: output shape {result[0].shape}, sum={result[0].sum():.4f}")
    print(f"Export successful!\n")

    return onnx_path, meta_path
```

**Step 2: Test export with untrained model**

Run: `python -c "
from model import ChordCNN
from export import export_onnx
m = ChordCNN(20)
names = [f'chord_{i}' for i in range(20)]
idx = {n: i for i, n in enumerate(names)}
export_onnx(m, names, idx)
"`
Expected: ONNX file created, validation passes, prints file size.

**Step 3: Commit**

```bash
git add pipeline/export.py
git commit -m "feat: add ONNX export with metadata JSON"
```

---

### Task 6: Training loop with progress bars and early stopping

**Files:**
- Create: `pipeline/train.py`

**Step 1: Create train.py**

```python
"""Training loop with progress bars, mixup, early stopping, and keyboard exit."""
import sys
import select
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from config import (
    LEARNING_RATE, WEIGHT_DECAY, MIN_LR, MAX_EPOCHS,
    EARLY_STOP_PATIENCE, LABEL_SMOOTHING, MIXUP_ALPHA, MODELS_DIR
)


def mixup_data(x, y, alpha, n_classes):
    """Apply mixup augmentation."""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0

    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    mixed_x = lam * x + (1 - lam) * x[index]

    # Convert to one-hot for mixup labels
    y_onehot = torch.zeros(batch_size, n_classes, device=x.device)
    y_onehot.scatter_(1, y.unsqueeze(1), 1.0)
    y_onehot_perm = y_onehot[index]
    mixed_y = lam * y_onehot + (1 - lam) * y_onehot_perm

    return mixed_x, mixed_y


def check_quit():
    """Non-blocking check if user pressed 'q'."""
    if select.select([sys.stdin], [], [], 0.0)[0]:
        key = sys.stdin.readline().strip()
        if key.lower() == 'q':
            return True
    return False


def train_model(model, train_loader, test_loader, class_weights, n_classes, device):
    """Full training loop. Returns trained model."""
    model = model.to(device)
    class_weights = class_weights.to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTHING)
    criterion_soft = nn.KLDivLoss(reduction='batchmean')
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                                   weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=MAX_EPOCHS, eta_min=MIN_LR)

    best_test_acc = 0.0
    patience_counter = 0
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_model_path = MODELS_DIR / "best_model.pt"

    print(f"\nTraining")
    print(f"{'='*70}")
    print(f"Device: {device}")
    print(f"Press 'q' + Enter to stop training early and save model.\n")

    for epoch in range(1, MAX_EPOCHS + 1):
        # --- Train ---
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:3d}/{MAX_EPOCHS}",
                     ncols=100, leave=True)

        for batch_x, batch_y in pbar:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            # Mixup
            mixed_x, mixed_y = mixup_data(batch_x, batch_y, MIXUP_ALPHA, n_classes)

            optimizer.zero_grad()
            logits = model(mixed_x)

            # KL div loss for soft labels from mixup
            log_probs = torch.log_softmax(logits, dim=1)
            loss = criterion_soft(log_probs, mixed_y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * batch_x.size(0)
            # Accuracy on original (non-mixed) for readability
            with torch.no_grad():
                preds = model(batch_x).argmax(dim=1)
                train_correct += (preds == batch_y).sum().item()
            train_total += batch_x.size(0)

            pbar.set_postfix({
                'loss': f'{train_loss/train_total:.4f}',
                'acc': f'{100*train_correct/train_total:.1f}%'
            })

        scheduler.step()
        train_loss /= train_total
        train_acc = 100 * train_correct / train_total

        # --- Test ---
        model.eval()
        test_loss = 0.0
        test_correct = 0
        test_total = 0

        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                test_loss += loss.item() * batch_x.size(0)
                preds = logits.argmax(dim=1)
                test_correct += (preds == batch_y).sum().item()
                test_total += batch_x.size(0)

        test_loss /= test_total
        test_acc = 100 * test_correct / test_total

        lr = optimizer.param_groups[0]['lr']
        print(f"  => Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.1f}% | "
              f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.1f}% | LR: {lr:.6f}")

        # Best model tracking
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
            print(f"  => New best test accuracy: {test_acc:.1f}% (model saved)")
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= EARLY_STOP_PATIENCE:
            print(f"\nEarly stopping: no improvement for {EARLY_STOP_PATIENCE} epochs.")
            break

        # Check for user quit
        if check_quit():
            print(f"\nUser requested stop. Saving current model...")
            torch.save(model.state_dict(), best_model_path)
            break

    # Load best model
    print(f"\nTraining complete. Best test accuracy: {best_test_acc:.1f}%")
    model.load_state_dict(torch.load(best_model_path, weights_only=True))
    print(f"{'='*70}\n")
    return model
```

**Step 2: Smoke test (won't fully train, just verify it runs)**

Run: `python -c "
import torch
from model import ChordCNN
from train import train_model
from torch.utils.data import TensorDataset, DataLoader
# Tiny fake data
X = torch.randn(100, 1, 4096)
y = torch.randint(0, 5, (100,))
loader = DataLoader(TensorDataset(X, y), batch_size=16)
weights = torch.ones(5)
m = ChordCNN(5)
# Patch max epochs for quick test
import config; config.MAX_EPOCHS = 2
train_model(m, loader, loader, weights, 5, 'cpu')
"`
Expected: 2 epochs with progress bars and metrics printed.

**Step 3: Commit**

```bash
git add pipeline/train.py
git commit -m "feat: add training loop with mixup, progress bars, early stopping"
```

---

### Task 7: Real-time inference test

**Files:**
- Create: `pipeline/realtime_test.py`

**Step 1: Create realtime_test.py**

```python
"""Real-time chord classification from audio input."""
import sys
import json
import threading
import numpy as np
import onnxruntime as ort
import sounddevice as sd
from datetime import datetime
from pathlib import Path
from config import SAMPLE_RATE, WINDOW_SIZE, GATE_THRESHOLD_DB, MODELS_DIR
from scipy.special import softmax


def db_from_rms(rms):
    """Convert RMS amplitude to dB."""
    if rms < 1e-10:
        return -100.0
    return 20 * np.log10(rms)


def run_realtime_test():
    """Run real-time chord classification on audio input."""
    onnx_path = MODELS_DIR / "chord_classifier.onnx"
    meta_path = MODELS_DIR / "model_metadata.json"

    if not onnx_path.exists() or not meta_path.exists():
        print("Error: Model files not found. Run training first.")
        return

    with open(meta_path) as f:
        metadata = json.load(f)

    labels = metadata["labels"]
    gate_db = metadata["gate_threshold_db"]

    # Load ONNX model
    sess = ort.InferenceSession(str(onnx_path))
    input_name = sess.get_inputs()[0].name

    # Find UAD Apollo or default input
    devices = sd.query_devices()
    input_device = None
    for i, dev in enumerate(devices):
        if 'apollo' in dev['name'].lower() and dev['max_input_channels'] > 0:
            input_device = i
            break

    if input_device is not None:
        print(f"Using audio device: {devices[input_device]['name']}")
    else:
        input_device = sd.default.device[0]
        print(f"UAD Apollo not found. Using default input: {devices[input_device]['name']}")

    print(f"\nReal-Time Chord Detection")
    print(f"{'='*70}")
    print(f"Window: {WINDOW_SIZE} samples ({WINDOW_SIZE/SAMPLE_RATE*1000:.1f}ms)")
    print(f"Gate: {gate_db} dB")
    print(f"Classes: {len(labels)}")
    print(f"Press Ctrl+C to stop.\n")

    # Shared state for quit
    quit_flag = threading.Event()

    def audio_callback(indata, frames, time_info, status):
        if status:
            print(f"  [Audio status: {status}]")

        audio = indata[:, 0].astype(np.float32)

        # Gate check
        rms = np.sqrt(np.mean(audio ** 2))
        level_db = db_from_rms(rms)
        if level_db < gate_db:
            return

        # Peak normalize
        peak = np.max(np.abs(audio))
        if peak > 1e-6:
            audio = audio / peak

        # Reshape for model: [1, 1, 4096]
        audio_input = audio.reshape(1, 1, -1)

        # Inference
        logits = sess.run(None, {input_name: audio_input})[0][0]
        probs = softmax(logits)

        # Top 3
        top3_idx = np.argsort(probs)[-3:][::-1]
        top3 = [(labels[i], int(probs[i] * 100)) for i in top3_idx]

        timestamp = datetime.now().strftime("%d%m%Y_%H:%M:%S")
        chord_str = ",".join(f"{name}_{conf}" for name, conf in top3)
        print(f"{timestamp}_{chord_str}")

    try:
        with sd.InputStream(
            device=input_device,
            channels=1,
            samplerate=SAMPLE_RATE,
            blocksize=WINDOW_SIZE,
            callback=audio_callback,
        ):
            print("Listening... (Ctrl+C to stop)\n")
            while not quit_flag.is_set():
                sd.sleep(100)
    except KeyboardInterrupt:
        print(f"\n{'='*70}")
        print("Real-time test stopped.")
        print(f"Model saved at: {MODELS_DIR / 'chord_classifier.onnx'}")
```

**Step 2: Commit** (can't fully test without audio device in this context)

```bash
git add pipeline/realtime_test.py
git commit -m "feat: add real-time chord inference from audio input"
```

---

### Task 8: Main pipeline entry point

**Files:**
- Create: `pipeline/run.py`

**Step 1: Create run.py**

```python
#!/usr/bin/env python3
"""
Chord Classification Pipeline — Single Entry Point

Usage: python run.py
"""
import os
import sys
import subprocess
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent


def ensure_venv():
    """Create and activate virtual environment if needed."""
    venv_dir = SCRIPT_DIR / ".venv"
    if not venv_dir.exists():
        print("Setting up Python environment...")
        subprocess.check_call([sys.executable, "-m", "venv", str(venv_dir)])

    # Determine pip and python paths in venv
    if sys.platform == "win32":
        pip_path = venv_dir / "Scripts" / "pip"
        python_path = venv_dir / "Scripts" / "python"
    else:
        pip_path = venv_dir / "bin" / "pip"
        python_path = venv_dir / "bin" / "python"

    # If we're not already running in the venv, re-exec
    if not sys.prefix.endswith(".venv"):
        print("Installing dependencies...")
        subprocess.check_call([str(pip_path), "install", "--upgrade", "pip", "-q"])
        subprocess.check_call([str(pip_path), "install", "-r",
                               str(SCRIPT_DIR / "requirements.txt"), "-q"])
        print("Re-launching in virtual environment...\n")
        os.execv(str(python_path), [str(python_path), __file__] + sys.argv[1:])

    return venv_dir


def main():
    ensure_venv()

    import torch
    from synth_generator import generate_missing_synthetic_data
    from data_loader import prepare_data
    from model import ChordCNN, print_model_summary
    from train import train_model
    from export import export_onnx
    from realtime_test import run_realtime_test

    print(f"\n{'='*70}")
    print(f"  CHORD CLASSIFICATION PIPELINE")
    print(f"{'='*70}\n")

    # Step 1: Generate missing synthetic data
    print("[1/5] Generating synthetic data...")
    generate_missing_synthetic_data()

    # Step 2: Load and prepare data
    print("[2/5] Loading and preparing data...")
    train_loader, test_loader, class_names, label_to_idx, class_weights, n_classes = prepare_data()

    # Step 3: Create model and show architecture
    print("[3/5] Creating model...")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = ChordCNN(n_classes)
    print_model_summary(model)

    # Step 4: Train
    print("[4/5] Training...")
    model = train_model(model, train_loader, test_loader, class_weights, n_classes, device)

    # Step 5: Export to ONNX
    print("[5/5] Exporting to ONNX...")
    model = model.cpu()
    export_onnx(model, class_names, label_to_idx)

    # Step 6: Real-time test
    print("\nStarting real-time test...")
    answer = input("Run real-time chord detection? [Y/n]: ").strip().lower()
    if answer != 'n':
        run_realtime_test()
    else:
        print("Skipping real-time test. Pipeline complete!")


if __name__ == "__main__":
    main()
```

**Step 2: Test the full pipeline**

Run: `cd /Users/noyavitan/Desktop/ChordClassification/pipeline && python3.11 run.py`
Expected: Venv created, deps installed, synthetic data generated, data loaded with summary table, model summary printed, training starts with progress bars. After training: ONNX exported, real-time test prompt.

**Step 3: Commit**

```bash
git add pipeline/run.py
git commit -m "feat: add main pipeline entry point with full workflow"
```

---

### Task 9: End-to-end integration test

**Step 1: Run the complete pipeline**

Run: `cd /Users/noyavitan/Desktop/ChordClassification/pipeline && python3.11 run.py`

**Step 2: Verify outputs exist**

Run:
```bash
ls -la ../models/chord_classifier.onnx ../models/model_metadata.json
cat ../models/model_metadata.json
```

Expected: Both files exist, metadata contains correct labels matching folder names.

**Step 3: Verify ONNX model works independently**

Run: `python -c "
import onnxruntime as ort, numpy as np, json
sess = ort.InferenceSession('../models/chord_classifier.onnx')
meta = json.load(open('../models/model_metadata.json'))
x = np.random.randn(1, 1, 4096).astype(np.float32)
out = sess.run(None, {'audio_input': x})[0]
print(f'Output shape: {out.shape}, Classes: {len(meta[\"labels\"])}')
print(f'Labels: {meta[\"labels\"]}')
"`

Expected: Output shape matches number of classes, labels match folder names.

**Step 4: Final commit**

```bash
git add -A
git commit -m "feat: complete chord classification pipeline v1"
```
