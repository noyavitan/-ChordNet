"""
Feature extraction for chord classification.
NUMPY-ONLY implementation -- every operation maps directly to C++/JUCE.

C++ porting guide:
  - np.fft.rfft       -> juce::dsp::FFT::performRealOnlyForwardTransform
  - np.abs             -> std::abs on std::complex<float>
  - np.hanning         -> juce::dsp::WindowingFunction<float>(size, hann)
  - np.log2            -> std::log2
  - array indexing     -> std::vector or std::array

See cpp_reference/chroma_extraction.h for complete C++ implementation.
"""
import numpy as np
from config import SAMPLE_RATE, WINDOW_SIZE, N_CHROMA


# Precompute the chroma mapping matrix (frequency bin -> pitch class)
# This is a constant that gets computed once, same in C++
def _build_chroma_filter(n_fft, sr, n_chroma=12):
    """Build a matrix that maps FFT magnitude bins to chroma bins.

    Each FFT bin's center frequency is mapped to its nearest pitch class.
    Bins below C1 (~32.7 Hz) or above B8 (~7902 Hz) are ignored.

    C++ equivalent: precompute an int[n_bins] array mapping each bin
    to its chroma index (0-11), or -1 if out of range.
    """
    n_bins = n_fft // 2 + 1
    freqs = np.arange(n_bins) * sr / n_fft

    # Mapping: freq -> pitch class (0=C, 1=C#, ..., 11=B)
    # Using equal temperament: chroma = 12 * log2(f / C0) mod 12
    # C0 = 16.3516 Hz (MIDI note 12)
    C0 = 16.3516

    chroma_map = np.zeros((n_chroma, n_bins), dtype=np.float32)

    for i in range(n_bins):
        f = freqs[i]
        if f < 32.0 or f > 8000.0:  # skip DC and very high freqs
            continue
        # Which pitch class does this frequency belong to?
        pitch = 12.0 * np.log2(f / C0)
        chroma_idx = int(round(pitch)) % 12
        chroma_map[chroma_idx, i] = 1.0

    return chroma_map


# Precomputed constants
_HANN_WINDOW = np.hanning(WINDOW_SIZE).astype(np.float32)
_CHROMA_FILTER = _build_chroma_filter(WINDOW_SIZE, SAMPLE_RATE, N_CHROMA)


def extract_chroma(audio_window):
    """Extract 12-bin chroma feature from a single audio window.

    Args:
        audio_window: np.float32 array of shape (WINDOW_SIZE,), peak-normalized to [-1,1]

    Returns:
        np.float32 array of shape (12,), L2-normalized chroma vector

    C++ equivalent (pseudocode):
        1. applyHannWindow(audioBuffer, hannWindow, WINDOW_SIZE)
        2. fft.performRealOnlyForwardTransform(audioBuffer)
        3. computeMagnitude(fftOutput, magnitudes, nBins)
        4. for each bin: chroma[chromaMap[bin]] += magnitudes[bin]
        5. l2Normalize(chroma, 12)
    """
    # Step 1: Apply Hann window
    windowed = audio_window * _HANN_WINDOW

    # Step 2: FFT
    spectrum = np.fft.rfft(windowed)

    # Step 3: Magnitude spectrum
    magnitudes = np.abs(spectrum).astype(np.float32)

    # Step 4: Map to chroma bins (matrix multiply)
    chroma = _CHROMA_FILTER @ magnitudes

    # Step 5: L2 normalize
    norm = np.sqrt(np.sum(chroma ** 2))
    if norm > 1e-6:
        chroma = chroma / norm

    return chroma


def extract_chroma_stacked(audio_windows):
    """Extract stacked chroma features from consecutive windows.

    Args:
        audio_windows: list of np.float32 arrays, each (WINDOW_SIZE,)

    Returns:
        np.float32 array of shape (n_frames * 12,), concatenated chroma vectors
    """
    chromas = [extract_chroma(w) for w in audio_windows]
    return np.concatenate(chromas)


def get_feature_dim(feature_mode, window_size, n_stack=1):
    """Get the feature dimension for a given mode and config."""
    if feature_mode == "chroma":
        return N_CHROMA * n_stack
    elif feature_mode == "raw":
        return window_size
    else:
        raise ValueError(f"Unknown feature mode: {feature_mode}")
