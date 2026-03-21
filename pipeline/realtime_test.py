"""Real-time chord classification from audio input with EMA smoothing."""
import json
import numpy as np
import onnxruntime as ort
import sounddevice as sd
from collections import deque
from datetime import datetime
from scipy.special import softmax
from features import extract_chroma
from config import SAMPLE_RATE, WINDOW_SIZE, MODELS_DIR


def db_from_rms(rms):
    if rms < 1e-10:
        return -100.0
    return 20 * np.log10(rms)


def run_realtime_test():
    onnx_path = MODELS_DIR / "chord_classifier.onnx"
    meta_path = MODELS_DIR / "model_metadata.json"

    if not onnx_path.exists() or not meta_path.exists():
        print(f"Error: Model not found at {onnx_path}")
        return

    with open(meta_path) as f:
        metadata = json.load(f)

    labels = metadata["labels"]
    gate_db = metadata["gate_threshold_db"]
    ema_alpha = metadata.get("ema_smoothing", 0.3)
    n_stack = metadata.get("chroma_stack_frames", 8)

    sess = ort.InferenceSession(str(onnx_path))
    input_name = sess.get_inputs()[0].name

    devices = sd.query_devices()
    input_device = None
    for i, dev in enumerate(devices):
        name_lower = dev['name'].lower()
        if ('universal audio' in name_lower or 'apollo' in name_lower) and dev['max_input_channels'] > 0:
            input_device = i
            break

    if input_device is not None:
        print(f"Using audio device: {devices[input_device]['name']} (input 1)")
    else:
        input_device = sd.default.device[0]
        if isinstance(input_device, int) and input_device >= 0:
            print(f"UAD not found. Using default: {devices[input_device]['name']}")
        else:
            print("Using system default input.")
            input_device = None

    print(f"\nReal-Time Chord Detection")
    print(f"{'='*70}")
    print(f"Window: {WINDOW_SIZE} samples ({WINDOW_SIZE/SAMPLE_RATE*1000:.1f}ms)")
    print(f"Gate: {gate_db} dB | EMA smoothing: {ema_alpha}")
    print(f"Chroma stack: {n_stack} frames | Classes: {len(labels)}")
    print(f"Press Ctrl+C to stop.\n")

    chroma_history = deque(maxlen=n_stack)
    ema_probs = None
    prev_rms = 0.0

    def audio_callback(indata, frames, time_info, status):
        nonlocal ema_probs, prev_rms
        if status:
            print(f"  [Audio status: {status}]")

        audio = indata[:, 0].astype(np.float32)
        rms = np.sqrt(np.mean(audio ** 2))
        rms_db = db_from_rms(rms)

        if rms_db < gate_db:
            ema_probs = None
            chroma_history.clear()
            prev_rms = 0.0
            return

        # Detect new chord onset: energy jump or re-entry from silence
        onset = prev_rms < 1e-6 or (rms > prev_rms * 3.0)
        prev_rms = rms

        if onset:
            chroma_history.clear()
            ema_probs = None

        peak = np.max(np.abs(audio))
        if peak > 1e-6:
            audio = audio / peak

        chroma = extract_chroma(audio)
        chroma_history.append(chroma)
        while len(chroma_history) < n_stack:
            chroma_history.appendleft(chroma)

        stacked = np.concatenate(list(chroma_history)).reshape(1, -1)
        logits = sess.run(None, {input_name: stacked})[0][0]
        probs = softmax(logits)

        if ema_probs is None:
            ema_probs = probs
        else:
            ema_probs = ema_alpha * probs + (1 - ema_alpha) * ema_probs

        best_idx = np.argmax(ema_probs)
        best_name = labels[best_idx]
        best_conf = int(ema_probs[best_idx] * 100)
        timestamp = datetime.now().strftime("%d%m%Y_%H:%M:%S.") + f"{datetime.now().microsecond // 1000:03d}"
        print(f"{timestamp}_{best_name}_{best_conf}")

    try:
        with sd.InputStream(device=input_device, channels=1, samplerate=SAMPLE_RATE,
                            blocksize=WINDOW_SIZE, callback=audio_callback):
            print("Listening... (Ctrl+C to stop)\n")
            while True:
                sd.sleep(100)
    except KeyboardInterrupt:
        print(f"\n{'='*70}")
        print("Real-time test stopped.")
        print(f"Model: {onnx_path}")
