/*
 * Stand-in for NeuralAudio in tests/plugin_test.cpp: a "model" is a gain
 * read from the file ("gain=<x>"), loading takes a few ms like a real one,
 * and every create/delete is counted with the thread that did it, so the
 * test can prove the audio thread never frees a model.
 */
#pragma once
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <unistd.h>

namespace stub {
inline std::atomic<int> live{0};
inline std::atomic<int> deleted_on_audio{0};
inline pthread_t audio_thread;
inline std::atomic<bool> audio_thread_set{false};
inline std::atomic<float> dc{0.0f};   /* added to every model's output */
inline bool on_audio() {
    return audio_thread_set.load() && pthread_equal(pthread_self(), audio_thread);
}
}

namespace NeuralAudio {

class NeuralModel {
public:
    float gain = 1.0f;
    float quality = 1.0f;
    NeuralModel() { stub::live++; }
    virtual ~NeuralModel() {
        stub::live--;
        if (stub::on_audio()) stub::deleted_on_audio++;
    }
    static NeuralModel *CreateFromFile(const char *path) {
        FILE *f = fopen(path, "r");
        if (!f) return nullptr;
        float g = 1.0f;
        int ok = fscanf(f, "gain=%f", &g);
        fclose(f);
        if (ok != 1) return nullptr;
        usleep(3000);
        NeuralModel *m = new NeuralModel();
        m->gain = g;
        return m;
    }
    static void SetDefaultMaxAudioBufferSize(int) {}
    float GetSampleRate() { return 48000.0f; }
    void Process(float *in, float *out, size_t n) {
        float d = stub::dc.load();
        for (size_t i = 0; i < n; i++) out[i] = in[i] * gain + d;
    }
    float GetQualityScaleFactor() { return quality; }
    bool IsQualityChangeRealtimeSafe(float) { return true; }
    void SetQualityScaleFactor(float q) { quality = q; }
};

class NeuralModelLoader {
public:
    float default_quality = 1.0f;
    void SetDefaultMaxAudioBufferSize(int) {}
    void SetExternalSampleRate(float) {}
    void SetDefaultQualityScaleFactor(float q) { default_quality = q; }
    NeuralModel *CreateFromFile(const char *path) {
        NeuralModel *m = NeuralModel::CreateFromFile(path);
        if (m) m->quality = default_quality;
        return m;
    }
};

}  // namespace NeuralAudio
