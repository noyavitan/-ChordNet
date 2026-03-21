"""Load, window, split, and augment chord audio data."""
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset, DataLoader
from collections import Counter
from tabulate import tabulate
from features import extract_chroma
from config import (
    SAMPLE_RATE, WINDOW_SIZE, HOP_SIZE, REAL_DATA_DIR, SYNTH_DATA_DIR,
    TEST_RATIO, BATCH_SIZE, AUG_GAIN_DB, AUG_NOISE_SNR_MIN,
    AUG_NOISE_SNR_MAX, N_CHROMA, CHROMA_STACK_FRAMES
)


def discover_classes():
    dirs = sorted([d.name for d in REAL_DATA_DIR.iterdir() if d.is_dir()])
    label_to_idx = {name: i for i, name in enumerate(dirs)}
    return dirs, label_to_idx


def load_and_window(wav_path):
    audio, sr = sf.read(str(wav_path), dtype='float32')
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    peak = np.max(np.abs(audio))
    if peak > 1e-6:
        audio = audio / peak
    windows = []
    for start in range(0, len(audio) - WINDOW_SIZE + 1, HOP_SIZE):
        windows.append(audio[start:start + WINDOW_SIZE])
    return windows


def windows_to_chroma_stacked(windows):
    chromas = [extract_chroma(w) for w in windows]
    n_stack = CHROMA_STACK_FRAMES
    stacked = []
    for i in range(len(chromas)):
        frames = []
        for j in range(n_stack):
            idx = i - (n_stack - 1) + j
            frames.append(chromas[max(0, idx)])
        stacked.append(np.concatenate(frames))
    return stacked


def load_dataset_from_dir(data_dir, label_to_idx):
    all_features = []
    all_labels = []
    feat_dim = N_CHROMA * CHROMA_STACK_FRAMES

    for chord_name, idx in label_to_idx.items():
        chord_dir = data_dir / chord_name
        if not chord_dir.exists():
            continue
        for wav_path in sorted(chord_dir.glob("*.wav")):
            windows = load_and_window(wav_path)
            features = windows_to_chroma_stacked(windows)
            all_features.extend(features)
            all_labels.extend([idx] * len(features))

    if not all_features:
        return np.zeros((0, feat_dim), dtype=np.float32), np.array([], dtype=np.int64)
    return np.array(all_features, dtype=np.float32), np.array(all_labels, dtype=np.int64)


def stratified_split(features, labels, test_ratio, seed=42):
    if len(labels) == 0:
        feat_dim = features.shape[1] if features.ndim == 2 else 0
        empty_f = np.zeros((0, feat_dim), dtype=np.float32)
        empty_l = np.array([], dtype=np.int64)
        return empty_f, empty_l, empty_f, empty_l

    rng = np.random.RandomState(seed)
    train_idx, test_idx = [], []
    for cls in np.unique(labels):
        cls_indices = np.where(labels == cls)[0]
        rng.shuffle(cls_indices)
        n_test = max(1, int(len(cls_indices) * test_ratio))
        test_idx.extend(cls_indices[:n_test])
        train_idx.extend(cls_indices[n_test:])
    return (features[train_idx], labels[train_idx],
            features[test_idx], labels[test_idx])


def compute_class_weights(labels, n_classes):
    counts = np.bincount(labels, minlength=n_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = 1.0 / counts
    weights = weights / weights.sum() * n_classes
    return torch.FloatTensor(weights)


class ChordDataset(Dataset):
    def __init__(self, features, labels, augment=False):
        self.features = torch.FloatTensor(features)
        self.labels = torch.LongTensor(labels)
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = self.features[idx].clone()
        y = self.labels[idx]
        if self.augment:
            x = self._apply_augmentations(x)
        return x, y

    def _apply_augmentations(self, x):
        # Per-bin scaling (simulates voicing/dynamic variation)
        scale = 1.0 + (torch.rand(x.shape[-1]) * 2 - 1) * 0.15
        x = x * scale
        # Light noise
        x = x + torch.randn_like(x) * 0.02
        # Re-normalize per chroma frame
        for i in range(0, x.shape[-1], N_CHROMA):
            frame = x[i:i + N_CHROMA]
            norm = frame.pow(2).sum().sqrt()
            if norm > 1e-6:
                x[i:i + N_CHROMA] = frame / norm
        return x


def print_data_summary(class_names, real_train_l, real_test_l, synth_train_l, synth_test_l):
    feat_dim = N_CHROMA * CHROMA_STACK_FRAMES
    print(f"\nData Summary (chroma, feat_dim={feat_dim})")
    print(f"{'='*70}")

    headers = ["Class", "Real Train", "Real Test", "Synth Train", "Synth Test", "Total"]
    rows = []
    rt = Counter(real_train_l.tolist()) if len(real_train_l) else {}
    re = Counter(real_test_l.tolist()) if len(real_test_l) else {}
    st = Counter(synth_train_l.tolist()) if len(synth_train_l) else {}
    se = Counter(synth_test_l.tolist()) if len(synth_test_l) else {}

    for i, name in enumerate(class_names):
        r = [name, rt.get(i, 0), re.get(i, 0), st.get(i, 0), se.get(i, 0)]
        r.append(sum(r[1:]))
        rows.append(r)

    totals = ["TOTAL"] + [sum(r[i] for r in rows) for i in range(1, 6)]
    rows.append(totals)
    print(tabulate(rows, headers=headers, tablefmt="grid"))
    print(f"{'='*70}\n")


def prepare_data():
    class_names, label_to_idx = discover_classes()
    n_classes = len(class_names)
    feat_dim = N_CHROMA * CHROMA_STACK_FRAMES

    print(f"Discovered {n_classes} chord classes: {class_names}")

    real_feats, real_labels = load_dataset_from_dir(REAL_DATA_DIR, label_to_idx)
    synth_feats, synth_labels = load_dataset_from_dir(SYNTH_DATA_DIR, label_to_idx)

    real_train_f, real_train_l, real_test_f, real_test_l = stratified_split(real_feats, real_labels, TEST_RATIO)
    synth_train_f, synth_train_l, synth_test_f, synth_test_l = stratified_split(synth_feats, synth_labels, TEST_RATIO)

    print_data_summary(class_names, real_train_l, real_test_l, synth_train_l, synth_test_l)

    train_parts_f = [p for p in [real_train_f, synth_train_f] if len(p) > 0]
    train_parts_l = [p for p in [real_train_l, synth_train_l] if len(p) > 0]
    test_parts_f = [p for p in [real_test_f, synth_test_f] if len(p) > 0]
    test_parts_l = [p for p in [real_test_l, synth_test_l] if len(p) > 0]

    train_feats = np.concatenate(train_parts_f) if train_parts_f else np.zeros((0, feat_dim), dtype=np.float32)
    train_labels = np.concatenate(train_parts_l) if train_parts_l else np.zeros(0, dtype=np.int64)
    test_feats = np.concatenate(test_parts_f) if test_parts_f else np.zeros((0, feat_dim), dtype=np.float32)
    test_labels = np.concatenate(test_parts_l) if test_parts_l else np.zeros(0, dtype=np.int64)

    rng = np.random.RandomState(42)
    perm = rng.permutation(len(train_labels))
    train_feats, train_labels = train_feats[perm], train_labels[perm]

    class_weights = compute_class_weights(train_labels, n_classes)

    train_dataset = ChordDataset(train_feats, train_labels, augment=True)
    test_dataset = ChordDataset(test_feats, test_labels, augment=False)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    return train_loader, test_loader, class_names, label_to_idx, class_weights, n_classes, feat_dim
