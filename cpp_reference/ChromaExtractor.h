/**
 * ChromaExtractor.h
 *
 * Chroma feature extraction for JUCE — matches the Python pipeline exactly.
 * Drop this into your JUCE project alongside your ONNX Runtime inference.
 *
 * Usage in processBlock:
 *   1. Feed audio samples via pushSample()
 *   2. When a full window is ready, getChromaFeatures() returns the stacked feature vector
 *   3. Feed that vector to your ONNX model
 *
 * This implementation uses only juce::dsp::FFT and basic math.
 * No external dependencies beyond JUCE.
 */

#pragma once
#include <juce_dsp/juce_dsp.h>
#include <array>
#include <vector>
#include <cmath>
#include <deque>

class ChromaExtractor
{
public:
    static constexpr int NUM_CHROMA = 12;

    ChromaExtractor (int windowSize = 4096, int numStackFrames = 8, float sampleRate = 44100.0f)
        : fftOrder (static_cast<int> (std::log2 (windowSize))),
          fftSize (windowSize),
          numBins (windowSize / 2 + 1),
          stackFrames (numStackFrames),
          sr (sampleRate),
          fft (fftOrder)
    {
        // Precompute Hann window
        hannWindow.resize (fftSize);
        for (int i = 0; i < fftSize; ++i)
            hannWindow[i] = 0.5f * (1.0f - std::cos (2.0f * M_PI * i / fftSize));

        // Precompute chroma bin mapping
        // chromaMap[bin] = pitch class (0-11), or -1 if out of range
        chromaMap.resize (numBins, -1);
        const float C0 = 16.3516f;
        for (int i = 0; i < numBins; ++i)
        {
            float freq = static_cast<float> (i) * sampleRate / static_cast<float> (fftSize);
            if (freq >= 32.0f && freq <= 8000.0f)
            {
                float pitch = 12.0f * std::log2 (freq / C0);
                chromaMap[i] = static_cast<int> (std::round (pitch)) % 12;
                if (chromaMap[i] < 0)
                    chromaMap[i] += 12;
            }
        }

        // FFT working buffer (needs 2x size for JUCE FFT)
        fftBuffer.resize (fftSize * 2, 0.0f);

        // Audio ring buffer
        audioBuffer.resize (fftSize, 0.0f);
        writePos = 0;
        samplesCollected = 0;

        // Chroma frame history
        chromaHistory.clear();
    }

    /** Push a single audio sample. Call this from processBlock for each sample. */
    void pushSample (float sample)
    {
        audioBuffer[writePos] = sample;
        writePos = (writePos + 1) % fftSize;
        ++samplesCollected;
    }

    /** Returns true when enough samples have been collected for a new frame. */
    bool isFrameReady() const
    {
        return samplesCollected >= fftSize;
    }

    /**
     * Extract chroma features and return the stacked feature vector.
     * Call this when isFrameReady() returns true.
     * Returns a vector of size NUM_CHROMA * stackFrames.
     */
    std::vector<float> getChromaFeatures()
    {
        samplesCollected = 0;

        // Copy audio buffer in correct order (ring buffer unwrap)
        for (int i = 0; i < fftSize; ++i)
        {
            int idx = (writePos + i) % fftSize;
            fftBuffer[i] = audioBuffer[idx] * hannWindow[i];
        }
        // Zero the imaginary part
        for (int i = fftSize; i < fftSize * 2; ++i)
            fftBuffer[i] = 0.0f;

        // In-place FFT
        fft.performRealOnlyForwardTransform (fftBuffer.data());

        // Compute magnitudes and accumulate into chroma bins
        std::array<float, NUM_CHROMA> chroma{};
        for (int i = 0; i < numBins; ++i)
        {
            float real = fftBuffer[i * 2];
            float imag = fftBuffer[i * 2 + 1];
            float mag = std::sqrt (real * real + imag * imag);

            if (chromaMap[i] >= 0)
                chroma[chromaMap[i]] += mag;
        }

        // L2 normalize
        float norm = 0.0f;
        for (int i = 0; i < NUM_CHROMA; ++i)
            norm += chroma[i] * chroma[i];
        norm = std::sqrt (norm);
        if (norm > 1e-6f)
            for (int i = 0; i < NUM_CHROMA; ++i)
                chroma[i] /= norm;

        // Add to history
        chromaHistory.push_back (chroma);
        while (static_cast<int> (chromaHistory.size()) > stackFrames)
            chromaHistory.pop_front();

        // Pad if not enough history
        while (static_cast<int> (chromaHistory.size()) < stackFrames)
            chromaHistory.push_front (chromaHistory.front());

        // Stack into output vector
        std::vector<float> output (NUM_CHROMA * stackFrames);
        for (int f = 0; f < stackFrames; ++f)
            for (int c = 0; c < NUM_CHROMA; ++c)
                output[f * NUM_CHROMA + c] = chromaHistory[f][c];

        return output;
    }

    /** Call on silence to reset the smoothing state. */
    void reset()
    {
        chromaHistory.clear();
        samplesCollected = 0;
    }

private:
    int fftOrder;
    int fftSize;
    int numBins;
    int stackFrames;
    float sr;

    juce::dsp::FFT fft;
    std::vector<float> hannWindow;
    std::vector<int> chromaMap;
    std::vector<float> fftBuffer;
    std::vector<float> audioBuffer;
    int writePos;
    int samplesCollected;

    std::deque<std::array<float, NUM_CHROMA>> chromaHistory;
};

/*
 * JUCE processBlock integration example:
 *
 * // In your PluginProcessor.h:
 *   ChromaExtractor chromaExtractor { 4096, 8, 44100.0f };
 *   OnnxRuntime onnxSession;           // your ONNX inference wrapper
 *   std::vector<float> emaProbs;       // EMA smoothed probabilities
 *   float emaAlpha = 0.3f;
 *
 * // In processBlock:
 *   auto* channelData = buffer.getReadPointer(0);  // mono input 1
 *   for (int i = 0; i < buffer.getNumSamples(); ++i)
 *   {
 *       chromaExtractor.pushSample(channelData[i]);
 *
 *       if (chromaExtractor.isFrameReady())
 *       {
 *           // Gate check
 *           float rms = buffer.getRMSLevel(0, 0, buffer.getNumSamples());
 *           float dbLevel = juce::Decibels::gainToDecibels(rms);
 *           if (dbLevel < -60.0f)
 *           {
 *               chromaExtractor.reset();
 *               continue;
 *           }
 *
 *           auto features = chromaExtractor.getChromaFeatures();
 *
 *           // Run ONNX inference
 *           auto logits = onnxSession.run(features);
 *           auto probs = softmax(logits);
 *
 *           // EMA smoothing
 *           if (emaProbs.empty())
 *               emaProbs = probs;
 *           else
 *               for (size_t j = 0; j < probs.size(); ++j)
 *                   emaProbs[j] = emaAlpha * emaProbs[j] + (1 - emaAlpha) * probs[j];
 *
 *           // emaProbs now has your smoothed chord predictions
 *       }
 *   }
 */
