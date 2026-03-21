# Chord Classification Pipeline Design

## Goal
Real-time guitar chord classification from raw audio. Train a 1D CNN in Python, export to ONNX for use in a C++ JUCE application. Single command to run full pipeline.

## Data

### Real Data
- Source: `ChordsRealData/` -- each subfolder is a class label
- Currently 20 C-root chord types, 8-18 WAV files each (~3.6s, 44.1kHz, mono, 24-bit)
- Adding a new chord = adding a new folder with WAVs. Pipeline auto-discovers classes.

### Synthetic Data
- Source: `ChordsSyntheticData/` -- auto-generated, mirrors real data folder structure
- 7 files per chord class, each 1/3 the average real data duration (~1.2s)
- Generated from additive synthesis: fundamental + harmonics per chord note, guitar-like envelope (fast attack, slow decay), varied velocities
- Pipeline generates missing synthetic data automatically before training

### Preprocessing
- Resample to 44.1kHz if needed
- Peak-normalize to [-1, 1]
- Slice into 4096-sample windows (hop 2048, 50% overlap)
- Split: 80% train / 20% test, stratified by class
- Real and synthetic split independently, then merged

### Augmentations (on-the-fly, training only)
- Gain variation: +/- 3dB random
- Additive white noise: SNR 30-50dB
- Time shift: +/- 50 samples random offset

## Model Architecture

1D CNN with residual blocks, ~150K parameters.

```
Input: [batch, 1, 4096]

Conv1D(1->32, k=64, s=2) + BN + ReLU     -> [b, 32, 2017]
MaxPool1D(2)                               -> [b, 32, 1008]
ResBlock(32->64, k=16)                     -> [b, 64, 1008]
MaxPool1D(2)                               -> [b, 64, 504]
ResBlock(64->128, k=8)                     -> [b, 128, 504]
MaxPool1D(2)                               -> [b, 128, 252]
ResBlock(128->256, k=4)                    -> [b, 256, 252]
AdaptiveAvgPool1D(1)                       -> [b, 256, 1]
Flatten                                    -> [b, 256]
Dropout(0.3)                               -> [b, 256]
Dense(256->N_classes) + Softmax            -> [b, N_classes]
```

ResBlock = Conv1D + BN + ReLU + Conv1D + BN + skip connection + ReLU

## Training

- Optimizer: AdamW, lr=1e-3, weight_decay=1e-4
- Scheduler: Cosine annealing to 1e-5
- Loss: Weighted cross-entropy (inverse class frequency) + label smoothing (0.1)
- Mixup: alpha=0.3
- Epochs: 200 max, early stop patience=20 on test accuracy
- Batch size: 64
- Keyboard interrupt: `q` key stops training gracefully, saves model
- Per epoch output: progress bar, train loss, train acc, test loss, test acc

## ONNX Export

Model exported with companion `model_metadata.json`:
```json
{
  "sample_rate": 44100,
  "window_size": 4096,
  "normalization": "peak",
  "gate_threshold_db": -60,
  "labels": ["C", "C11", ...],
  "label_to_index": {"C": 0, ...}
}
```

## Real-Time Inference

- Audio input: UAD Apollo input 1 via sounddevice
- Frame size: 4096 samples
- Gate: skip if RMS < -60dB (print `--silence--`)
- Inference: ONNX Runtime
- Output per line: `DDMMYYYY_HH:MM:SS_Chord1_conf,Chord2_conf,Chord3_conf`
- Top 3 predictions by confidence
- Exit: `q` key, model already saved

## Project Structure

```
ChordClassification/
  ChordsRealData/
  ChordsSyntheticData/
  pipeline/
    run.py              # single entry point
    config.py           # all constants and paths
    data_loader.py      # scan folders, slice, split, augment
    synth_generator.py  # generate synthetic chord WAVs
    model.py            # 1D CNN with residual blocks
    train.py            # training loop
    realtime_test.py    # live inference
    export.py           # ONNX export with metadata
    requirements.txt    # Python dependencies
  models/               # saved ONNX + metadata
  docs/plans/
```

## Single Command
```bash
cd pipeline && python run.py
```
Auto-creates venv if needed, generates synthetic data, trains, exports, runs real-time test.
