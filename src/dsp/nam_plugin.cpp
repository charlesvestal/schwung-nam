/*
 * NAM Audio FX Plugin - Neural Amp Modeler for Move Anything
 *
 * Wraps the NeuralAudio library (MIT, by Mike Oliphant) to run .nam and
 * .aidax neural-network guitar-amp models as a Signal Chain audio effect.
 *
 * Includes built-in cabinet impulse response (IR) convolution for amp-only
 * models. Loads mono WAV files from the cabs/ directory and convolves via
 * uniformly partitioned FFT convolution (cab_conv.h) - zero added latency,
 * cheap enough for the full MAX_IR_LEN. Cabinet "None" turns it off.
 *
 * Dependencies (all header-only / static, permissive licenses):
 *   NeuralAudio  - MIT      - Mike Oliphant
 *   Eigen        - MPL2     - Eigen contributors
 *   RTNeural     - BSD-3    - Jatin Chowdhury
 *   math_approx  - BSD-3    - Jatin Chowdhury
 *   nlohmann/json- MIT      - Niels Lohmann
 *   pffft        - FFTPACK  - Julien Pommier
 *
 * Audio: 44100 Hz, 128 frames/block, stereo interleaved int16 in-place.
 * NAM models are mono - we sum L+R to mono, process, write back to both.
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <dirent.h>
#include <sys/stat.h>
#include <algorithm>
#include <string>
#include <new>
#include <atomic>
#include <pthread.h>
#include <sched.h>
#include <semaphore.h>
#include <errno.h>
#include <sys/sysinfo.h>

/* NeuralAudio */
#include "NeuralAudio/NeuralModel.h"

#include "cab_conv.h"

/* Move Anything API */
extern "C" {
#include "plugin_api_v1.h"
}

/* ======================================================================== */

#define MAX_MODELS 256
#define MAX_CABS 256
#define MAX_NAME_LEN 128
#define MAX_PATH_LEN 512
#define FRAMES_PER_BLOCK 128
#define MAX_IR_LEN 8192
#define SAMPLE_RATE 44100
/* A file is read up to MAX_IR_LEN samples at SAMPLE_RATE, so up to this
 * many at its own rate (enough for 176.4 kHz). */
#define MAX_IR_FILE_LEN (MAX_IR_LEN * 4)
/* An IR longer than MAX_IR_LEN is faded out over its last this-many taps
 * instead of cut off mid-tail. */
#define IR_FADE_TAPS 256

/* Freed models and cabs wait in this many slots for the loader thread to
 * free them. Between two of its sweeps the audio thread can retire at most
 * two of each, so two slots mean a swap never has to wait for one. */
#define RETIRE_SLOTS 2

/* Smart bypass: after this many consecutive silent input blocks (~1 s, longer
 * than any model's receptive field and the longest cab IR) skip the model and
 * the cab entirely. Their state has been fed silence by then, so waking up
 * does not replay stale audio. */
#define SILENCE_THRESHOLD 1.0e-4f   /* ~ -80 dBFS */
#define SILENT_BLOCKS_TO_BYPASS 345

/* The model runs on a worker thread at this SCHED_FIFO priority, below
 * Move's audio threads (70), on a core other than Move's audio thread. */
#define WORKER_PRIORITY 65

static const host_api_v1_t *g_host = nullptr;

static void plugin_log(const char *msg) {
    if (g_host && g_host->log) g_host->log(msg);
}

/* ======================================================================== */
/* WAV reader - minimal parser for cab IR files                              */
/* ======================================================================== */

/* Read a mono float IR from a WAV file: PCM 16/24/32 or float 32/64, first
 * channel. Returns number of samples read, or 0 on failure; *rate_out is
 * the file's sample rate. */
static int load_wav_ir(const char *path, float *out, int max_samples, int *rate_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;

    /* RIFF header */
    char riff_id[4];
    uint32_t file_size;
    char wave_id[4];
    if (fread(riff_id, 1, 4, f) != 4 || memcmp(riff_id, "RIFF", 4) != 0) { fclose(f); return 0; }
    if (fread(&file_size, 4, 1, f) != 1) { fclose(f); return 0; }
    if (fread(wave_id, 1, 4, f) != 4 || memcmp(wave_id, "WAVE", 4) != 0) { fclose(f); return 0; }

    uint16_t audio_format = 0, num_channels = 0, bits_per_sample = 0;
    uint32_t sample_rate = 0, data_size = 0;
    bool found_fmt = false, found_data = false;

    /* Parse chunks */
    while (!found_data) {
        char chunk_id[4];
        uint32_t chunk_size;
        if (fread(chunk_id, 1, 4, f) != 4) break;
        if (fread(&chunk_size, 4, 1, f) != 1) break;

        if (memcmp(chunk_id, "fmt ", 4) == 0) {
            if (chunk_size < 16) { fclose(f); return 0; }
            fread(&audio_format, 2, 1, f);
            fread(&num_channels, 2, 1, f);
            fread(&sample_rate, 4, 1, f);
            uint32_t byte_rate; fread(&byte_rate, 4, 1, f);
            uint16_t block_align; fread(&block_align, 2, 1, f);
            fread(&bits_per_sample, 2, 1, f);
            /* Skip any extra fmt bytes */
            if (chunk_size > 16) fseek(f, chunk_size - 16, SEEK_CUR);
            found_fmt = true;
        } else if (memcmp(chunk_id, "data", 4) == 0) {
            data_size = chunk_size;
            found_data = true;
        } else {
            fseek(f, chunk_size, SEEK_CUR);
        }
    }

    if (!found_fmt || !found_data) { fclose(f); return 0; }
    /* Accept PCM (1) or IEEE float (3) */
    if (audio_format != 1 && audio_format != 3) { fclose(f); return 0; }
    /* A malformed header would divide by zero below */
    if (bits_per_sample < 8 || num_channels == 0 || sample_rate == 0) { fclose(f); return 0; }
    *rate_out = (int)sample_rate;

    int bytes_per_sample = bits_per_sample / 8;
    int total_samples = data_size / (bytes_per_sample * num_channels);
    if (total_samples > max_samples) total_samples = max_samples;

    int read_count = 0;
    for (int i = 0; i < total_samples; i++) {
        float sample = 0.0f;
        if (audio_format == 1 && bits_per_sample == 16) {
            int16_t s; fread(&s, 2, 1, f);
            sample = s / 32768.0f;
        } else if (audio_format == 1 && bits_per_sample == 24) {
            uint8_t b[3]; fread(b, 1, 3, f);
            int32_t s = (b[0] | (b[1] << 8) | (b[2] << 16));
            if (s & 0x800000) s |= 0xFF000000; /* sign extend */
            sample = s / 8388608.0f;
        } else if (audio_format == 1 && bits_per_sample == 32) {
            int32_t s; fread(&s, 4, 1, f);
            sample = s / 2147483648.0f;
        } else if (audio_format == 3 && bits_per_sample == 32) {
            fread(&sample, 4, 1, f);
        } else if (audio_format == 3 && bits_per_sample == 64) {
            double d; fread(&d, 8, 1, f);
            sample = (float)d;
        } else {
            fclose(f); return 0;
        }
        /* Skip extra channels */
        if (num_channels > 1) {
            fseek(f, bytes_per_sample * (num_channels - 1), SEEK_CUR);
        }
        out[read_count++] = sample;
    }

    fclose(f);

    char msg[MAX_PATH_LEN + 128];
    snprintf(msg, sizeof(msg), "NAM: loaded cab IR %s (%d samples, %d ch, %d bit, fmt %d)",
             path, read_count, num_channels, bits_per_sample, audio_format);
    plugin_log(msg);

    return read_count;
}

/* ======================================================================== */
/* Instance                                                                  */
/* ======================================================================== */

typedef struct {
    char module_dir[MAX_PATH_LEN];

    /* Model. The audio thread swaps pending_model in and parks the old one
     * in a retired slot; the loader thread (or destroy) frees it. Nothing is
     * allocated, freed or read from disk on the audio thread. */
    NeuralAudio::NeuralModel *model;
    std::atomic<NeuralAudio::NeuralModel *> pending_model;  /* set by loader thread */
    NeuralAudio::NeuralModelLoader *loader;  /* used only by the loader thread */
    std::atomic<NeuralAudio::NeuralModel *> retired_model[RETIRE_SLOTS];
    std::atomic<bool> loading;
    /* The loader thread is JOINABLE, never detached: destroy_instance must
     * know it has left this library's code before the host dlclose()s it.
     * A detached thread could still be in model_loader_thread's epilogue
     * after storing loading=false, and execute an unmapped page. */
    pthread_t loader_thread;
    bool loader_joinable;
    char model_path[MAX_PATH_LEN];
    char model_name[MAX_NAME_LEN];

    /* Latest requested model and cab paths, guarded by req_lock. A request
     * made while a load is in flight is queued here rather than dropped, so
     * a state restore arriving during the initial default load still wins.
     * An empty req_cab_path is "None". */
    pthread_mutex_t req_lock;
    char req_path[MAX_PATH_LEN];
    bool req_pending;
    char req_cab_path[MAX_PATH_LEN];
    bool req_cab_pending;

    /* Scanned model files */
    int model_count;
    char model_names[MAX_MODELS][MAX_NAME_LEN];
    char model_paths[MAX_MODELS][MAX_PATH_LEN];
    int current_model_index;

    /* Cabinet IR, built by the loader thread and handed over like the
     * model. pending_cab == CAB_NONE asks the audio thread to drop it. */
    cab_conv_t *cab;     /* convolver, nullptr = no cabinet ("None") */
    std::atomic<cab_conv_t *> pending_cab;
    std::atomic<cab_conv_t *> retired_cab[RETIRE_SLOTS];
    std::atomic<bool> cab_bypass;  /* true = skip convolution; read by the worker */
    char cab_name[MAX_NAME_LEN];

    /* Scanned cab files */
    int cab_count;
    char cab_names[MAX_CABS][MAX_NAME_LEN];
    char cab_paths[MAX_CABS][MAX_PATH_LEN];
    int current_cab_index;  /* -1 = None */

    /* A2 slimmable quality (1.0 = full model, lower = cheaper). The audio
     * thread applies it when the model says that is realtime safe; otherwise
     * it takes effect on the next model load. */
    std::atomic<float> quality;
    float applied_quality;

    bool smart_bypass;
    int silent_blocks;

    /* Parameters */
    float input_level;   /* 0.0 - 1.0 knob position */
    float output_level;  /* 0.0 - 1.0 knob position */
    float input_gain;    /* linear gain */
    float output_gain;   /* linear gain */

    /* Audio buffers (avoid per-block allocation) */
    float mono_in[FRAMES_PER_BLOCK];
    float mono_out[FRAMES_PER_BLOCK];

    /* Worker thread. The audio thread hands it one block at a time, only
     * when it is idle (done == submitted), and outputs the block it finished
     * last time: one block of latency, and the audio thread never waits.
     * work_in/work_frames belong to the worker from submit until done;
     * work_out belongs to the audio thread whenever done == submitted.
     * The model, the cab and their hand-over slots belong to whichever
     * thread runs process_mono; modes switch only while the worker is idle. */
    std::atomic<bool> threaded;      /* param: run the model on the worker */
    bool running_threaded;           /* audio thread: current mode */
    bool worker_started;
    std::atomic<bool> worker_stop;
    pthread_t worker;
    sem_t work_sem;
    std::atomic<uint32_t> submitted;
    std::atomic<uint32_t> done;
    bool have_output;                /* work_out holds a block to play */
    int work_frames;
    float work_in[FRAMES_PER_BLOCK];
    float work_out[FRAMES_PER_BLOCK];
    std::atomic<int> audio_cpu;      /* core the audio thread last ran on */
    uint32_t blocks;                 /* audio thread: blocks seen */
    int nprocs;
    std::atomic<uint32_t> misses;    /* blocks the worker didn't finish in time */

    /* Set by the loader once a model is published, so the audio thread knows
     * there is something to run without reading model, which the worker owns. */
    std::atomic<bool> has_model;

} nam_instance_t;

/* ======================================================================== */
/* Helpers                                                                   */
/* ======================================================================== */

/* Map 0-1 knob to dB range (-24 to +12), then to linear gain */
static float knob_to_gain(float knob) {
    float db = -24.0f + knob * 36.0f;  /* 0 -> -24dB, 0.5 -> -6dB, 1.0 -> +12dB */
    return powf(10.0f, db / 20.0f);
}

static inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

/* Strip directory and extension from path to get display name */
static void path_to_name(const char *path, char *name, int name_len) {
    const char *slash = strrchr(path, '/');
    const char *base = slash ? slash + 1 : path;
    const char *dot = strrchr(base, '.');
    int len = dot ? (int)(dot - base) : (int)strlen(base);
    if (len >= name_len) len = name_len - 1;
    memcpy(name, base, len);
    name[len] = '\0';
}

/* Check if filename ends with .nam or .json or .aidax */
static bool is_model_file(const char *name) {
    const char *dot = strrchr(name, '.');
    if (!dot) return false;
    return (strcasecmp(dot, ".nam") == 0 ||
            strcasecmp(dot, ".json") == 0 ||
            strcasecmp(dot, ".aidax") == 0);
}

/* Check if filename ends with .wav or .ir */
static bool is_cab_file(const char *name) {
    const char *dot = strrchr(name, '.');
    if (!dot) return false;
    return (strcasecmp(dot, ".wav") == 0 ||
            strcasecmp(dot, ".ir") == 0);
}

/* Add matching files in dir_path to the arrays, naming each "<prefix><stem>".
 * Descends one level of subfolders, so models/a2/foo.nam lists as "a2/foo". */
static int scan_into(const char *dir_path, const char *prefix, int depth,
                     char names[][MAX_NAME_LEN], char paths[][MAX_PATH_LEN],
                     int count, int max_entries, bool (*filter)(const char *)) {
    DIR *dir = opendir(dir_path);
    if (!dir) return count;

    struct dirent *entry;
    while ((entry = readdir(dir)) != nullptr && count < max_entries) {
        if (entry->d_name[0] == '.') continue;

        char path[MAX_PATH_LEN];
        snprintf(path, sizeof(path), "%s/%s", dir_path, entry->d_name);

        struct stat st;
        if (depth == 0 && stat(path, &st) == 0 && S_ISDIR(st.st_mode)) {
            char sub_prefix[MAX_NAME_LEN];
            snprintf(sub_prefix, sizeof(sub_prefix), "%s/", entry->d_name);
            count = scan_into(path, sub_prefix, 1, names, paths, count, max_entries, filter);
            continue;
        }
        if (!filter(entry->d_name)) continue;

        char stem[MAX_NAME_LEN];
        path_to_name(entry->d_name, stem, MAX_NAME_LEN);
        snprintf(paths[count], MAX_PATH_LEN, "%s", path);
        snprintf(names[count], MAX_NAME_LEN, "%s%s", prefix, stem);
        count++;
    }
    closedir(dir);
    return count;
}

/* Generic directory scanner - populates parallel name/path arrays.
 * Returns file count. */
static int scan_directory(const char *dir_path,
                          char names[][MAX_NAME_LEN],
                          char paths[][MAX_PATH_LEN],
                          int max_entries,
                          bool (*filter)(const char *)) {
    int count = scan_into(dir_path, "", 0, names, paths, 0, max_entries, filter);

    /* Sort alphabetically by name */
    for (int i = 0; i < count - 1; i++) {
        for (int j = i + 1; j < count; j++) {
            if (strcasecmp(names[i], names[j]) > 0) {
                char tmp_name[MAX_NAME_LEN], tmp_path[MAX_PATH_LEN];
                memcpy(tmp_name, names[i], MAX_NAME_LEN);
                memcpy(tmp_path, paths[i], MAX_PATH_LEN);
                memcpy(names[i], names[j], MAX_NAME_LEN);
                memcpy(paths[i], paths[j], MAX_PATH_LEN);
                memcpy(names[j], tmp_name, MAX_NAME_LEN);
                memcpy(paths[j], tmp_path, MAX_PATH_LEN);
            }
        }
    }

    return count;
}

/* Scan models directory and populate instance model list */
static void scan_models(nam_instance_t *inst) {
    char models_dir[MAX_PATH_LEN];
    snprintf(models_dir, sizeof(models_dir), "%s/models", inst->module_dir);

    inst->model_count = scan_directory(models_dir,
                                       inst->model_names, inst->model_paths,
                                       MAX_MODELS, is_model_file);

    char msg[128];
    snprintf(msg, sizeof(msg), "NAM: found %d model files", inst->model_count);
    plugin_log(msg);
}

/* Scan cabs directory and populate instance cab list */
static void scan_cabs(nam_instance_t *inst) {
    char cabs_dir[MAX_PATH_LEN];
    snprintf(cabs_dir, sizeof(cabs_dir), "%s/cabs", inst->module_dir);

    inst->cab_count = scan_directory(cabs_dir,
                                     inst->cab_names, inst->cab_paths,
                                     MAX_CABS, is_cab_file);

    char msg[128];
    snprintf(msg, sizeof(msg), "NAM: found %d cab IR files", inst->cab_count);
    plugin_log(msg);
}

/* Resample an IR to SAMPLE_RATE with a Blackman-windowed sinc, low-passed
 * at the lower of the two Nyquists. An IR recorded at 48 kHz and played at
 * 44.1 kHz would otherwise be 9% too long and every resonance 9% too low.
 * Loader thread only. Returns the new length, or 0 on allocation failure. */
static int resample_ir(const float *in, int in_len, int in_rate, float **out) {
    const int half = 16;  /* taps each side */
    const double ratio = (double)SAMPLE_RATE / in_rate;
    const double cutoff = ratio < 1.0 ? ratio : 1.0;
    int out_len = (int)ceil(in_len * ratio);
    float *res = (float *)calloc(out_len, sizeof(float));
    if (!res) return 0;

    for (int j = 0; j < out_len; j++) {
        double t = j / ratio;  /* position in input samples */
        int k0 = (int)floor(t) - half + 1;
        double sum = 0.0;
        for (int k = k0; k < k0 + 2 * half; k++) {
            if (k < 0 || k >= in_len) continue;
            double x = t - k;
            double w = 0.42 + 0.5 * cos(M_PI * x / half) + 0.08 * cos(2 * M_PI * x / half);
            double s = fabs(x) < 1e-9 ? 1.0 : sin(M_PI * cutoff * x) / (M_PI * cutoff * x);
            sum += in[k] * cutoff * s * w;
        }
        /* Output samples are 1/ratio as dense: scale so the IR's gain (its
         * sum, the response at DC) stays what it was. */
        res[j] = (float)(sum / ratio);
    }
    *out = res;
    return out_len;
}

/* "No cabinet", as a value pending_cab can carry. Never freed. */
static cab_conv_t g_cab_none;
#define CAB_NONE (&g_cab_none)

static void free_cab(cab_conv_t *c) {
    if (c && c != CAB_NONE) cab_conv_free(c);
}

/* Read a cab IR and build its convolver. Loader thread only: file I/O,
 * allocation and FFTs. Returns nullptr on failure. */
static cab_conv_t *build_cab(const char *path) {
    float *ir = (float *)calloc(MAX_IR_FILE_LEN, sizeof(float));
    if (!ir) return nullptr;

    int rate = SAMPLE_RATE;
    int file_len = load_wav_ir(path, ir, MAX_IR_FILE_LEN, &rate);
    int ir_len = file_len;
    if (ir_len > 0 && rate != SAMPLE_RATE) {
        float *resampled = nullptr;
        ir_len = resample_ir(ir, file_len, rate, &resampled);
        free(ir);
        ir = resampled;
    }
    if (ir_len > MAX_IR_LEN) {
        ir_len = MAX_IR_LEN;
        for (int k = 0; k < IR_FADE_TAPS; k++) {
            float g = 0.5f * (1.0f + cosf((float)M_PI * (k + 1) / IR_FADE_TAPS));
            ir[ir_len - IR_FADE_TAPS + k] *= g;
        }
    }
    cab_conv_t *conv = ir_len > 0 ? cab_conv_create(ir, ir_len) : nullptr;
    free(ir);

    char msg[MAX_PATH_LEN + 96];
    if (conv)
        snprintf(msg, sizeof(msg), "NAM: built cab IR %s (%d taps at %d Hz, file %d Hz, %d partitions)",
                 path, ir_len, SAMPLE_RATE, rate, conv->parts);
    else
        snprintf(msg, sizeof(msg), "NAM: failed to load cab IR %s", path);
    plugin_log(msg);
    return conv;
}

/* Free everything the audio thread has retired. Loader thread / destroy. */
static void free_retired(nam_instance_t *inst) {
    for (int i = 0; i < RETIRE_SLOTS; i++) {
        delete inst->retired_model[i].exchange(nullptr, std::memory_order_acq_rel);
        free_cab(inst->retired_cab[i].exchange(nullptr, std::memory_order_acq_rel));
    }
}

/* Background loader thread. Keeps loading until no request is queued; a
 * model or cab superseded by a newer request mid-load is discarded instead
 * of published. */
static void *model_loader_thread(void *arg) {
    nam_instance_t *inst = (nam_instance_t *)arg;
    char path[MAX_PATH_LEN];
    char cab_path[MAX_PATH_LEN];
    char msg[MAX_PATH_LEN + 64];

    for (;;) {
        pthread_mutex_lock(&inst->req_lock);
        bool want_model = inst->req_pending;
        bool want_cab = inst->req_cab_pending;
        memcpy(path, inst->req_path, MAX_PATH_LEN);
        memcpy(cab_path, inst->req_cab_path, MAX_PATH_LEN);
        inst->req_pending = false;
        inst->req_cab_pending = false;
        pthread_mutex_unlock(&inst->req_lock);

        free_retired(inst);

        NeuralAudio::NeuralModel *new_model = nullptr;
        if (want_model) {
            snprintf(msg, sizeof(msg), "NAM: loading model %s", path);
            plugin_log(msg);
            inst->loader->SetDefaultQualityScaleFactor(inst->quality.load(std::memory_order_acquire));
            new_model = inst->loader->CreateFromFile(path);
            if (new_model)
                snprintf(msg, sizeof(msg), "NAM: model loaded successfully (sample_rate=%.0f)",
                         new_model->GetSampleRate());
            else
                snprintf(msg, sizeof(msg), "NAM: failed to load model %s", path);
            plugin_log(msg);
        }

        cab_conv_t *new_cab = nullptr;
        if (want_cab)
            new_cab = cab_path[0] ? build_cab(cab_path) : CAB_NONE;

        /* Publish under the lock, free AFTER unlocking: load requests take
         * req_lock on the SPI callback, and freeing a whole model inside it
         * would block it. The audio thread takes with exchange(), so a
         * non-null return is a publish it never saw, and ours to free. */
        NeuralAudio::NeuralModel *drop_model = nullptr;
        cab_conv_t *drop_cab = nullptr;
        pthread_mutex_lock(&inst->req_lock);
        if (new_model) {
            if (inst->req_pending)
                drop_model = new_model;   /* superseded */
            else
                drop_model = inst->pending_model.exchange(new_model, std::memory_order_acq_rel);
            inst->has_model.store(true, std::memory_order_release);
        }
        if (new_cab) {
            if (inst->req_cab_pending)
                drop_cab = new_cab;       /* superseded */
            else
                drop_cab = inst->pending_cab.exchange(new_cab, std::memory_order_acq_rel);
        }
        bool more = inst->req_pending || inst->req_cab_pending;
        if (!more)
            inst->loading.store(false, std::memory_order_release);
        pthread_mutex_unlock(&inst->req_lock);

        delete drop_model;
        free_cab(drop_cab);
        if (!more) return nullptr;
    }
}

/* Start the loader if it isn't running. Called with req_lock held; unlocks. */
static void start_loader_unlock(nam_instance_t *inst) {
    /* A running loader picks the queued request up when it finishes. */
    if (inst->loading.load(std::memory_order_acquire)) {
        pthread_mutex_unlock(&inst->req_lock);
        return;
    }
    inst->loading.store(true, std::memory_order_release);
    pthread_mutex_unlock(&inst->req_lock);

    /* loading was false, so the previous loader has published, unlocked
     * req_lock and is only returning: reap it before reusing the handle.
     * NEVER join while holding req_lock -- a loader still running needs the
     * lock to publish, and this is the SPI callback, so that deadlocks the
     * device's audio (it did, on a Move, before this was moved here). */
    if (inst->loader_joinable) {
        pthread_join(inst->loader_thread, nullptr);
        inst->loader_joinable = false;
    }

    if (pthread_create(&inst->loader_thread, nullptr, model_loader_thread, inst) == 0) {
        inst->loader_joinable = true;
    } else {
        /* Without this, loading stayed true forever and destroy hung. */
        inst->loading.store(false, std::memory_order_release);
        plugin_log("NAM: failed to start model loader thread");
    }
}

static void load_model_async(nam_instance_t *inst, const char *path) {
    pthread_mutex_lock(&inst->req_lock);
    strncpy(inst->model_path, path, MAX_PATH_LEN - 1);
    inst->model_path[MAX_PATH_LEN - 1] = '\0';
    /* Name it as the model list does ("a2/foo" for models/a2/foo.nam), so
     * a saved slot restores by name. */
    char models_dir[MAX_PATH_LEN];
    int n = snprintf(models_dir, sizeof(models_dir), "%s/models/", inst->module_dir);
    if (n > 0 && strncmp(path, models_dir, n) == 0) {
        snprintf(inst->model_name, MAX_NAME_LEN, "%s", path + n);
        char *dot = strrchr(inst->model_name, '.');
        if (dot && !strchr(dot, '/')) *dot = '\0';
    } else {
        path_to_name(path, inst->model_name, MAX_NAME_LEN);
    }
    memcpy(inst->req_path, inst->model_path, MAX_PATH_LEN);
    inst->req_pending = true;
    start_loader_unlock(inst);
}

/* Ask the loader for a cab (index >= 0) or for none (-1). The name and
 * index change now; the sound changes when the loader has built it. */
static void request_cab(nam_instance_t *inst, int index) {
    if (index >= inst->cab_count) return;
    pthread_mutex_lock(&inst->req_lock);
    if (index >= 0) {
        snprintf(inst->req_cab_path, MAX_PATH_LEN, "%s", inst->cab_paths[index]);
        snprintf(inst->cab_name, MAX_NAME_LEN, "%s", inst->cab_names[index]);
    } else {
        inst->req_cab_path[0] = '\0';
        inst->cab_name[0] = '\0';
    }
    inst->current_cab_index = index;
    inst->req_cab_pending = true;
    start_loader_unlock(inst);
}

static void load_cab(nam_instance_t *inst, int index) { request_cab(inst, index); }
static void unload_cab(nam_instance_t *inst) { request_cab(inst, -1); }

/* Audio thread: take a published model or cab, parking the old one in a
 * free retired slot. With no free slot the swap waits for a later block. */
template <typename T>
static int free_slot(std::atomic<T *> *slots) {
    for (int i = 0; i < RETIRE_SLOTS; i++)
        if (!slots[i].load(std::memory_order_acquire)) return i;
    return -1;
}

static void take_published(nam_instance_t *inst) {
    int slot = free_slot(inst->retired_model);
    if (slot >= 0) {
        NeuralAudio::NeuralModel *p = inst->pending_model.exchange(nullptr, std::memory_order_acq_rel);
        if (p) {
            if (inst->model) inst->retired_model[slot].store(inst->model, std::memory_order_release);
            inst->model = p;
            inst->applied_quality = p->GetQualityScaleFactor();
        }
    }
    slot = free_slot(inst->retired_cab);
    if (slot >= 0) {
        cab_conv_t *p = inst->pending_cab.exchange(nullptr, std::memory_order_acq_rel);
        if (p) {
            if (inst->cab) inst->retired_cab[slot].store(inst->cab, std::memory_order_release);
            inst->cab = (p == CAB_NONE) ? nullptr : p;
        }
    }
}

/* ======================================================================== */
/* audio_fx_api_v2 implementation                                            */
/* ======================================================================== */

#define AUDIO_FX_API_VERSION_2 2
#define AUDIO_FX_INIT_V2_SYMBOL "move_audio_fx_init_v2"

typedef struct audio_fx_api_v2 {
    uint32_t api_version;
    void* (*create_instance)(const char *module_dir, const char *config_json);
    void (*destroy_instance)(void *instance);
    void (*process_block)(void *instance, int16_t *audio_inout, int frames);
    void (*set_param)(void *instance, const char *key, const char *val);
    int (*get_param)(void *instance, const char *key, char *buf, int buf_len);
    void (*on_midi)(void *instance, const uint8_t *msg, int len, int source);
} audio_fx_api_v2_t;

typedef audio_fx_api_v2_t* (*audio_fx_init_v2_fn)(const host_api_v1_t *host);

static void *worker_thread(void *arg);

/* --- create_instance --- */
static void* v2_create_instance(const char *module_dir, const char *config_json) {
    (void)config_json;
    plugin_log("NAM: creating instance");

    nam_instance_t *inst = (nam_instance_t *)calloc(1, sizeof(nam_instance_t));
    if (!inst) return nullptr;

    inst->loader = new (std::nothrow) NeuralAudio::NeuralModelLoader();
    if (!inst->loader) {
        free(inst);
        return nullptr;
    }
    inst->loader->SetDefaultMaxAudioBufferSize(FRAMES_PER_BLOCK);
    inst->loader->SetExternalSampleRate(SAMPLE_RATE);

    strncpy(inst->module_dir, module_dir, MAX_PATH_LEN - 1);
    inst->model = nullptr;
    inst->pending_model.store(nullptr);
    inst->pending_cab.store(nullptr);
    for (int i = 0; i < RETIRE_SLOTS; i++) {
        inst->retired_model[i].store(nullptr);
        inst->retired_cab[i].store(nullptr);
    }
    inst->loading.store(false);
    pthread_mutex_init(&inst->req_lock, nullptr);
    inst->req_pending = false;
    inst->req_cab_pending = false;
    inst->current_model_index = -1;
    inst->smart_bypass = true;
    inst->silent_blocks = 0;

    /* Worker thread; without it, process on the audio thread as before */
    inst->threaded.store(true);
    inst->worker_stop.store(false);
    inst->submitted.store(0);
    inst->done.store(0);
    inst->misses.store(0);
    inst->audio_cpu.store(-1);
    inst->nprocs = get_nprocs();
    if (sem_init(&inst->work_sem, 0, 0) == 0) {
        if (pthread_create(&inst->worker, nullptr, worker_thread, inst) == 0) {
            inst->worker_started = true;
        } else {
            sem_destroy(&inst->work_sem);
            plugin_log("NAM: failed to start worker thread, processing inline");
        }
    }
    inst->running_threaded = inst->worker_started;
    inst->has_model.store(false);
    inst->quality.store(1.0f);
    inst->applied_quality = 1.0f;

    /* Cabinet IR defaults */
    inst->cab = nullptr;
    inst->cab_bypass = false;
    inst->cab_name[0] = '\0';
    inst->current_cab_index = -1;

    /* Defaults: input at 0.5 (-6dB), output at 0.5 (-6dB) */
    inst->input_level = 0.5f;
    inst->output_level = 0.5f;
    inst->input_gain = knob_to_gain(0.5f);
    inst->output_gain = knob_to_gain(0.5f);

    /* Scan for model files */
    scan_models(inst);

    /* Scan for cab IR files */
    scan_cabs(inst);

    /* Load first model if available */
    if (inst->model_count > 0) {
        inst->current_model_index = 0;
        load_model_async(inst, inst->model_paths[0]);
    }

    /* Load first cab if available */
    if (inst->cab_count > 0) {
        load_cab(inst, 0);
    }

    return inst;
}

/* --- destroy_instance --- */
static void v2_destroy_instance(void *instance) {
    nam_instance_t *inst = (nam_instance_t *)instance;
    if (!inst) return;

    /* Wait for any pending load AND for the loader thread to have left this
     * library: the host may dlclose() and unmap us right after we return. */
    if (inst->loader_joinable) {
        pthread_join(inst->loader_thread, nullptr);
        inst->loader_joinable = false;
    }

    /* Same for the worker, which also uses the model and the cab */
    if (inst->worker_started) {
        inst->worker_stop.store(true, std::memory_order_release);
        sem_post(&inst->work_sem);
        pthread_join(inst->worker, nullptr);
        sem_destroy(&inst->work_sem);
        inst->worker_started = false;
    }

    /* Models and cabs in every hand-over slot */
    delete inst->pending_model.load(std::memory_order_acquire);
    free_cab(inst->pending_cab.load(std::memory_order_acquire));
    free_retired(inst);
    delete inst->model;
    delete inst->loader;
    free_cab(inst->cab);

    pthread_mutex_destroy(&inst->req_lock);

    free(inst);
    plugin_log("NAM: instance destroyed");
}

/* Run the model and cab over one mono block. Called by whichever thread
 * owns them at the time: the worker, or the audio thread when not threaded.
 * Takes a newly loaded model or cab first. */
static void process_mono(nam_instance_t *inst, const float *in, float *out, int n) {
    take_published(inst);

    if (!inst->model) {
        memcpy(out, in, (size_t)n * sizeof(float));
        return;
    }

    float quality = inst->quality.load(std::memory_order_acquire);
    if (quality != inst->applied_quality &&
        inst->model->IsQualityChangeRealtimeSafe(quality)) {
        inst->model->SetQualityScaleFactor(quality);
        inst->applied_quality = quality;
    }

    /* NeuralAudio takes a non-const input pointer but does not write it */
    inst->model->Process(const_cast<float *>(in), out, (size_t)n);

    /* The convolver works in whole CAB_BLOCK blocks - the host's block size. */
    if (!inst->cab_bypass && inst->cab && n == CAB_BLOCK)
        cab_conv_process(inst->cab, out);
}

/* Keep the worker off the core the audio thread runs on. */
static void pin_away_from(nam_instance_t *inst, int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int i = 0; i < inst->nprocs; i++)
        if (i != cpu) CPU_SET(i, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

static void *worker_thread(void *arg) {
    nam_instance_t *inst = (nam_instance_t *)arg;

    struct sched_param sp;
    sp.sched_priority = WORKER_PRIORITY;
    int err = pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp);
    char msg[96];
    snprintf(msg, sizeof(msg), "NAM: worker thread at %s",
             err == 0 ? "SCHED_FIFO 65" : "normal priority (no SCHED_FIFO)");
    plugin_log(msg);

    int pinned_away = -1;
    for (;;) {
        while (sem_wait(&inst->work_sem) != 0 && errno == EINTR) {}
        if (inst->worker_stop.load(std::memory_order_acquire)) break;

        int cpu = inst->audio_cpu.load(std::memory_order_relaxed);
        if (cpu >= 0 && cpu != pinned_away) {
            pin_away_from(inst, cpu);
            pinned_away = cpu;
        }

        uint32_t seq = inst->submitted.load(std::memory_order_acquire);
        process_mono(inst, inst->work_in, inst->work_out, inst->work_frames);
        inst->done.store(seq, std::memory_order_release);
    }
    return nullptr;
}

/* --- process_block --- */
static void v2_process_block(void *instance, int16_t *audio_inout, int frames) {
    nam_instance_t *inst = (nam_instance_t *)instance;
    if (!inst) return;

    /* About once a second, note which core the audio thread is on, so the
     * worker can stay off it. */
    if ((inst->blocks++ & 0x1ff) == 0)
        inst->audio_cpu.store(sched_getcpu(), std::memory_order_relaxed);

    /* No model loaded yet - pass through untouched */
    if (!inst->has_model.load(std::memory_order_acquire)) return;

    int n = (frames > FRAMES_PER_BLOCK) ? FRAMES_PER_BLOCK : frames;

    /* Deinterleave stereo int16 -> mono float */
    float ig = inst->input_gain;
    float peak = 0.0f;
    for (int i = 0; i < n; i++) {
        float l = audio_inout[i * 2]     / 32768.0f;
        float r = audio_inout[i * 2 + 1] / 32768.0f;
        float m = (l + r) * 0.5f;
        peak = fmaxf(peak, fabsf(m));
        inst->mono_in[i] = m * ig;
    }

    /* The worker is idle when it has finished everything handed to it.
     * Only then may this thread touch work_in/work_out, the model or the
     * cab. */
    uint32_t sub = inst->submitted.load(std::memory_order_relaxed);
    bool idle = !inst->worker_started ||
                inst->done.load(std::memory_order_acquire) == sub;

    /* Smart bypass: after a stretch of silence, output silence without
     * running the model or the cab (but still take newly loaded ones). */
    if (peak > SILENCE_THRESHOLD || !inst->smart_bypass) {
        inst->silent_blocks = 0;
    } else if (inst->silent_blocks < SILENT_BLOCKS_TO_BYPASS) {
        inst->silent_blocks++;
    } else {
        if (idle) take_published(inst);
        inst->have_output = false;
        memset(audio_inout, 0, (size_t)n * 2 * sizeof(int16_t));
        return;
    }

    /* Switch modes only while the worker is idle, so the model never has
     * two users. */
    bool want = inst->threaded.load(std::memory_order_relaxed) && inst->worker_started;
    if (want != inst->running_threaded && idle) {
        inst->running_threaded = want;
        inst->have_output = false;
    }

    const float *result = nullptr;
    int result_frames = 0;
    if (!inst->running_threaded) {
        if (idle) {
            process_mono(inst, inst->mono_in, inst->mono_out, n);
            result = inst->mono_out;
            result_frames = n;
        }
    } else if (idle) {
        /* Play what the worker finished last block, then hand it this one */
        if (inst->have_output) {
            memcpy(inst->mono_out, inst->work_out, (size_t)inst->work_frames * sizeof(float));
            result = inst->mono_out;
            result_frames = inst->work_frames;
        }
        memcpy(inst->work_in, inst->mono_in, (size_t)n * sizeof(float));
        inst->work_frames = n;
        inst->submitted.store(sub + 1, std::memory_order_release);
        sem_post(&inst->work_sem);
        inst->have_output = true;
    } else {
        /* The worker missed its block: play silence and drop this input */
        inst->misses.fetch_add(1, std::memory_order_relaxed);
    }

    /* Convert back to stereo int16; silence where there is no result */
    float og = inst->output_gain;
    for (int i = 0; i < n; i++) {
        float s = i < result_frames ? clampf(result[i] * og, -1.0f, 1.0f) : 0.0f;
        int16_t sample = (int16_t)(s * 32767.0f);
        audio_inout[i * 2]     = sample;
        audio_inout[i * 2 + 1] = sample;
    }
}

/* Minimal JSON field readers for state restore — encoder writes a flat
 * {"key":value,...} object so strstr + atof/sscanf is enough. */
static int nam_json_get_float(const char *json, const char *key, float *out) {
    if (!json || !key || !out) return -1;
    char search[64];
    int n = snprintf(search, sizeof(search), "\"%s\":", key);
    if (n <= 0 || n >= (int)sizeof(search)) return -1;
    const char *p = strstr(json, search);
    if (!p) return -1;
    p += n;
    while (*p == ' ' || *p == '\t') p++;
    *out = (float)atof(p);
    return 0;
}

static int nam_json_get_int(const char *json, const char *key, int *out) {
    if (!json || !key || !out) return -1;
    char search[64];
    int n = snprintf(search, sizeof(search), "\"%s\":", key);
    if (n <= 0 || n >= (int)sizeof(search)) return -1;
    const char *p = strstr(json, search);
    if (!p) return -1;
    p += n;
    while (*p == ' ' || *p == '\t') p++;
    *out = atoi(p);
    return 0;
}

static int nam_json_get_string(const char *json, const char *key,
                               char *out, int out_len) {
    if (!json || !key || !out || out_len <= 0) return -1;
    char search[64];
    int n = snprintf(search, sizeof(search), "\"%s\":\"", key);
    if (n <= 0 || n >= (int)sizeof(search)) return -1;
    const char *p = strstr(json, search);
    if (!p) return -1;
    p += n;
    int i = 0;
    while (*p && *p != '"' && i < out_len - 1) {
        if (*p == '\\' && p[1]) { out[i++] = p[1]; p += 2; continue; }
        out[i++] = *p++;
    }
    out[i] = '\0';
    return i;
}

/* Look up an entry in a sorted name list (model or cab) by exact name.
 * Returns the index or -1 if not found. */
static int nam_find_name(char names[][MAX_NAME_LEN], int count,
                         const char *target) {
    if (!target || !target[0]) return -1;
    for (int i = 0; i < count; i++) {
        if (strcmp(names[i], target) == 0) return i;
    }
    return -1;
}

/* --- set_param --- */
static void v2_set_param(void *instance, const char *key, const char *val) {
    nam_instance_t *inst = (nam_instance_t *)instance;
    if (!inst || !key || !val) return;

    /* Bulk state restore from get_param("state"). Match by saved name
     * first (survives reordering after rescans), fall back to index.
     * Required for slot autosave round-trip — without this the host
     * silently bails on fx:state empty and drops the slot save. */
    if (strcmp(key, "state") == 0) {
        float f;
        int   i;
        char  name[MAX_NAME_LEN] = "";
        if (nam_json_get_float(val, "input_level", &f) == 0) {
            inst->input_level = clampf(f, 0.0f, 1.0f);
            inst->input_gain  = knob_to_gain(inst->input_level);
        }
        if (nam_json_get_float(val, "output_level", &f) == 0) {
            inst->output_level = clampf(f, 0.0f, 1.0f);
            inst->output_gain  = knob_to_gain(inst->output_level);
        }
        /* Model: prefer name (resilient to scan reorder), fall back to idx. */
        int target_model = -1;
        if (nam_json_get_string(val, "model_name", name, sizeof(name)) > 0)
            target_model = nam_find_name(inst->model_names, inst->model_count, name);
        if (target_model < 0 && nam_json_get_int(val, "model_index", &i) == 0)
            if (i >= 0 && i < inst->model_count) target_model = i;
        if (target_model >= 0 && target_model != inst->current_model_index) {
            inst->current_model_index = target_model;
            load_model_async(inst, inst->model_paths[target_model]);
        }
        /* Cab: same name-first / index-fallback pattern. A saved index of
         * -1 with no name is "None" (or no cabs existed when saved) and
         * must win over the default cab loaded at create time. */
        int target_cab = -1;
        bool saved_none = false;
        name[0] = '\0';
        if (nam_json_get_string(val, "cab_name", name, sizeof(name)) > 0)
            target_cab = nam_find_name(inst->cab_names, inst->cab_count, name);
        if (target_cab < 0 && nam_json_get_int(val, "cab_index", &i) == 0) {
            if (i >= 0 && i < inst->cab_count) target_cab = i;
            else if (i == -1 && !name[0]) saved_none = true;
        }
        if (target_cab >= 0 && target_cab != inst->current_cab_index)
            load_cab(inst, target_cab);
        else if (saved_none && inst->current_cab_index != -1)
            unload_cab(inst);
        if (nam_json_get_int(val, "cab_bypass", &i) == 0)
            inst->cab_bypass = (i != 0);
        if (nam_json_get_float(val, "quality", &f) == 0)
            inst->quality.store(clampf(f, 0.0f, 1.0f), std::memory_order_release);
        if (nam_json_get_int(val, "smart_bypass", &i) == 0)
            inst->smart_bypass = (i != 0);
        if (nam_json_get_int(val, "threaded", &i) == 0)
            inst->threaded.store(i != 0, std::memory_order_relaxed);
        return;
    }

    if (strcmp(key, "input_level") == 0) {
        inst->input_level = clampf(atof(val), 0.0f, 1.0f);
        inst->input_gain = knob_to_gain(inst->input_level);
    } else if (strcmp(key, "output_level") == 0) {
        inst->output_level = clampf(atof(val), 0.0f, 1.0f);
        inst->output_gain = knob_to_gain(inst->output_level);
    } else if (strcmp(key, "model_index") == 0) {
        int idx = atoi(val);
        if (idx >= 0 && idx < inst->model_count && idx != inst->current_model_index) {
            inst->current_model_index = idx;
            load_model_async(inst, inst->model_paths[idx]);
        }
    } else if (strcmp(key, "model") == 0) {
        /* Direct path load */
        load_model_async(inst, val);
    } else if (strcmp(key, "cab_index") == 0) {
        int idx = atoi(val);
        if (idx == -1 && inst->current_cab_index != -1) {
            unload_cab(inst);
        } else if (idx >= 0 && idx < inst->cab_count && idx != inst->current_cab_index) {
            load_cab(inst, idx);
        }
    } else if (strcmp(key, "cab_bypass") == 0) {
        inst->cab_bypass = (atoi(val) != 0);
        char msg[64];
        snprintf(msg, sizeof(msg), "NAM: cab bypass %s", inst->cab_bypass ? "on" : "off");
        plugin_log(msg);
    } else if (strcmp(key, "quality") == 0) {
        inst->quality.store(clampf(atof(val), 0.0f, 1.0f), std::memory_order_release);
    } else if (strcmp(key, "smart_bypass") == 0) {
        inst->smart_bypass = (atoi(val) != 0);
    } else if (strcmp(key, "threaded") == 0) {
        inst->threaded.store(atoi(val) != 0, std::memory_order_relaxed);
    }
}

/* --- get_param --- */
static int v2_get_param(void *instance, const char *key, char *buf, int buf_len) {
    nam_instance_t *inst = (nam_instance_t *)instance;
    if (!inst || !key || !buf) return -1;

    /* Bulk serialization for slot autosave. Persists both name and index
     * for model/cab so restore can survive directory rescans (name match
     * wins, index is a fallback). */
    if (strcmp(key, "state") == 0) {
        return snprintf(buf, buf_len,
            "{\"input_level\":%.4f,\"output_level\":%.4f,"
            "\"model_index\":%d,\"model_name\":\"%s\","
            "\"cab_index\":%d,\"cab_name\":\"%s\","
            "\"cab_bypass\":%d,\"quality\":%.2f,\"smart_bypass\":%d,\"threaded\":%d}",
            inst->input_level, inst->output_level,
            inst->current_model_index, inst->model_name,
            inst->current_cab_index, inst->cab_name,
            inst->cab_bypass ? 1 : 0,
            inst->quality.load(std::memory_order_acquire),
            inst->smart_bypass ? 1 : 0,
            inst->threaded.load(std::memory_order_relaxed) ? 1 : 0);
    }

    if (strcmp(key, "threaded") == 0)
        return snprintf(buf, buf_len, "%d", inst->threaded.load(std::memory_order_relaxed) ? 1 : 0);
    if (strcmp(key, "worker_misses") == 0)
        return snprintf(buf, buf_len, "%u", inst->misses.load(std::memory_order_relaxed));

    if (strcmp(key, "smart_bypass") == 0)
        return snprintf(buf, buf_len, "%d", inst->smart_bypass ? 1 : 0);

    if (strcmp(key, "quality") == 0)
        return snprintf(buf, buf_len, "%.2f", inst->quality.load(std::memory_order_acquire));

    if (strcmp(key, "input_level") == 0)
        return snprintf(buf, buf_len, "%.2f", inst->input_level);
    if (strcmp(key, "output_level") == 0)
        return snprintf(buf, buf_len, "%.2f", inst->output_level);
    if (strcmp(key, "model_name") == 0)
        return snprintf(buf, buf_len, "%s", inst->model_name[0] ? inst->model_name : "(none)");
    if (strcmp(key, "model_count") == 0)
        return snprintf(buf, buf_len, "%d", inst->model_count);
    if (strcmp(key, "model_index") == 0)
        return snprintf(buf, buf_len, "%d", inst->current_model_index);

    /* Dynamic model list for Shadow UI browser - rescan each time */
    if (strcmp(key, "model_list") == 0) {
        scan_models(inst);

        int written = 0;
        written += snprintf(buf + written, buf_len - written, "[");
        for (int i = 0; i < inst->model_count && written < buf_len - 40; i++) {
            if (i > 0) written += snprintf(buf + written, buf_len - written, ",");
            written += snprintf(buf + written, buf_len - written,
                "{\"label\":\"%s\",\"index\":%d}", inst->model_names[i], i);
        }
        written += snprintf(buf + written, buf_len - written, "]");
        return written;
    }

    if (strcmp(key, "loading") == 0)
        return snprintf(buf, buf_len, "%d", inst->loading.load(std::memory_order_acquire) ? 1 : 0);

    /* Cabinet params */
    if (strcmp(key, "cab_name") == 0)
        return snprintf(buf, buf_len, "%s", inst->cab_name[0] ? inst->cab_name : "None");
    if (strcmp(key, "cab_count") == 0)
        return snprintf(buf, buf_len, "%d", inst->cab_count);
    if (strcmp(key, "cab_index") == 0)
        return snprintf(buf, buf_len, "%d", inst->current_cab_index);
    if (strcmp(key, "cab_bypass") == 0)
        return snprintf(buf, buf_len, "%d", inst->cab_bypass ? 1 : 0);

    /* Dynamic cab list for Shadow UI browser - rescan each time. "None"
     * leads the list; the browser writes an item's index to cab_index. */
    if (strcmp(key, "cab_list") == 0) {
        scan_cabs(inst);

        int written = 0;
        written += snprintf(buf + written, buf_len - written,
                            "[{\"label\":\"None\",\"index\":-1}");
        for (int i = 0; i < inst->cab_count && written < buf_len - 40; i++) {
            written += snprintf(buf + written, buf_len - written, ",");
            written += snprintf(buf + written, buf_len - written,
                "{\"label\":\"%s\",\"index\":%d}", inst->cab_names[i], i);
        }
        written += snprintf(buf + written, buf_len - written, "]");
        return written;
    }

    /* ui_hierarchy - returned dynamically so model/cab name is current */
    if (strcmp(key, "ui_hierarchy") == 0) {
        const char *hierarchy = "{"
            "\"modes\":null,"
            "\"levels\":{"
                "\"root\":{"
                    "\"label\":\"NAM\","
                    "\"children\":null,"
                    "\"knobs\":[\"input_level\",\"output_level\"],"
                    "\"params\":["
                        "{\"key\":\"input_level\",\"label\":\"Input\"},"
                        "{\"key\":\"output_level\",\"label\":\"Output\"},"
                        "{\"key\":\"cab_bypass\",\"label\":\"Cab Bypass\"},"
                        "{\"key\":\"quality\",\"label\":\"A2 Quality\"},"
                        "{\"key\":\"smart_bypass\",\"label\":\"Smart Bypass\"},"
                        "{\"key\":\"threaded\",\"label\":\"Threaded\"},"
                        "{\"level\":\"models\",\"label\":\"Choose Model\"},"
                        "{\"level\":\"cabs\",\"label\":\"Choose Cabinet\"}"
                    "]"
                "},"
                "\"models\":{"
                    "\"label\":\"Model\","
                    "\"items_param\":\"model_list\","
                    "\"select_param\":\"model_index\","
                    "\"children\":null,"
                    "\"knobs\":[],"
                    "\"params\":[]"
                "},"
                "\"cabs\":{"
                    "\"label\":\"Cabinet\","
                    "\"items_param\":\"cab_list\","
                    "\"select_param\":\"cab_index\","
                    "\"children\":null,"
                    "\"knobs\":[],"
                    "\"params\":[]"
                "}"
            "}"
        "}";
        return snprintf(buf, buf_len, "%s", hierarchy);
    }

    return -1;
}

/* ======================================================================== */
/* Entry point                                                               */
/* ======================================================================== */

static audio_fx_api_v2_t g_fx_api_v2;

/* The only exported symbol: the plugin is built with -fvisibility=hidden. */
extern "C" __attribute__((visibility("default")))
audio_fx_api_v2_t* move_audio_fx_init_v2(const host_api_v1_t *host) {
    g_host = host;

    memset(&g_fx_api_v2, 0, sizeof(g_fx_api_v2));
    g_fx_api_v2.api_version     = AUDIO_FX_API_VERSION_2;
    g_fx_api_v2.create_instance = v2_create_instance;
    g_fx_api_v2.destroy_instance = v2_destroy_instance;
    g_fx_api_v2.process_block   = v2_process_block;
    g_fx_api_v2.set_param       = v2_set_param;
    g_fx_api_v2.get_param       = v2_get_param;
    g_fx_api_v2.on_midi         = nullptr; /* No MIDI handling needed */

    plugin_log("NAM: audio FX plugin initialized (NeuralAudio by Mike Oliphant)");

    return &g_fx_api_v2;
}
