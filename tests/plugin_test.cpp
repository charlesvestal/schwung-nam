/*
 * plugin_test - drives the real nam_plugin.cpp through its audio FX API,
 * with tests/stub/NeuralAudio standing in for the models (a model is a
 * gain). The main thread plays the SPI callback: it calls process_block,
 * set_param and get_param, as Schwung does. Checks that models and cabs
 * load off that thread, swap in whole, are never freed on it, and that
 * state round-trips.
 *
 *   tests/run.sh            # plain, ASan+UBSan, TSan
 */
#include "../src/dsp/nam_plugin.cpp"

#include <cassert>
#include <string>
#include <vector>
#include <sys/stat.h>

static int failures = 0;
#define CHECK(cond, ...)                                              \
    do {                                                              \
        if (!(cond)) {                                                \
            failures++;                                               \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);      \
            fprintf(stderr, __VA_ARGS__);                             \
            fprintf(stderr, "\n");                                    \
        }                                                             \
    } while (0)

static bool verbose = getenv("VERBOSE") != nullptr;
static void test_log(const char *msg) {
    if (verbose) fprintf(stderr, "  log: %s\n", msg);
}

static std::string g_dir;

static void write_file(const std::string &path, const std::string &body) {
    FILE *f = fopen(path.c_str(), "w");
    assert(f);
    fputs(body.c_str(), f);
    fclose(f);
}

/* Mono 16-bit WAV of the given samples at the given rate. */
static void write_wav(const std::string &path, const std::vector<float> &x, int rate) {
    FILE *f = fopen(path.c_str(), "wb");
    assert(f);
    uint32_t data = (uint32_t)x.size() * 2, riff = 36 + data, fmt_len = 16, byte_rate = rate * 2;
    uint16_t pcm = 1, ch = 1, align = 2, bits = 16;
    uint32_t r = (uint32_t)rate;
    fwrite("RIFF", 1, 4, f); fwrite(&riff, 4, 1, f); fwrite("WAVE", 1, 4, f);
    fwrite("fmt ", 1, 4, f); fwrite(&fmt_len, 4, 1, f);
    fwrite(&pcm, 2, 1, f); fwrite(&ch, 2, 1, f); fwrite(&r, 4, 1, f);
    fwrite(&byte_rate, 4, 1, f); fwrite(&align, 2, 1, f); fwrite(&bits, 2, 1, f);
    fwrite("data", 1, 4, f); fwrite(&data, 4, 1, f);
    for (float v : x) {
        int16_t s = (int16_t)lrintf(v * 32767.0f);
        fwrite(&s, 2, 1, f);
    }
    fclose(f);
}

static std::vector<float> impulse(int len, int at, float amp) {
    std::vector<float> x(len, 0.0f);
    x[at] = amp;
    return x;
}

static void make_module_dir() {
    const char *tmp = getenv("TMPDIR");
    std::string tmpl = std::string(tmp ? tmp : "/tmp") + "/nam_plugin_test.XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    assert(mkdtemp(buf.data()));
    g_dir = buf.data();
    mkdir((g_dir + "/models").c_str(), 0755);
    mkdir((g_dir + "/cabs").c_str(), 0755);
    write_file(g_dir + "/models/a.nam", "gain=1.0");
    write_file(g_dir + "/models/b.nam", "gain=0.5");
    write_file(g_dir + "/models/c-bad.nam", "not a model");
    mkdir((g_dir + "/models/z-sub").c_str(), 0755);
    write_file(g_dir + "/models/z-sub/q.nam", "gain=0.25");
    write_wav(g_dir + "/cabs/d0.wav", impulse(64, 0, 1.0f), 44100);   /* identity */
    write_wav(g_dir + "/cabs/d5.wav", impulse(64, 5, 0.5f), 44100);   /* 5 samples late, half */
    write_wav(g_dir + "/cabs/e48k.wav", impulse(480, 96, 1.0f), 48000);  /* 2 ms late, at 48 kHz */
    write_wav(g_dir + "/cabs/f-long.wav", impulse(10000, 0, 1.0f), 44100); /* over MAX_IR_LEN */
    write_file(g_dir + "/cabs/g-bad.wav", "not a wav");                    /* fails to load */
}

static audio_fx_api_v2_t *api;

/* One block through process_block: an impulse of amp at sample at, both
 * channels. Returns the left channel as floats. */
static std::vector<float> run_block(void *inst, int at, float amp) {
    int16_t io[FRAMES_PER_BLOCK * 2] = {0};
    if (at >= 0) io[at * 2] = io[at * 2 + 1] = (int16_t)lrintf(amp * 32767.0f);
    api->process_block(inst, io, FRAMES_PER_BLOCK);
    std::vector<float> out(FRAMES_PER_BLOCK);
    for (int i = 0; i < FRAMES_PER_BLOCK; i++) out[i] = io[i * 2] / 32767.0f;
    return out;
}

static std::vector<float> run_block_stereo(void *inst, int at, float amp, std::vector<float> *right) {
    int16_t io[FRAMES_PER_BLOCK * 2] = {0};
    if (at >= 0) io[at * 2] = io[at * 2 + 1] = (int16_t)lrintf(amp * 32767.0f);
    api->process_block(inst, io, FRAMES_PER_BLOCK);
    std::vector<float> out(FRAMES_PER_BLOCK);
    right->assign(FRAMES_PER_BLOCK, 0.0f);
    for (int i = 0; i < FRAMES_PER_BLOCK; i++) {
        out[i] = io[i * 2] / 32767.0f;
        (*right)[i] = io[i * 2 + 1] / 32767.0f;
    }
    return out;
}

static bool idle(nam_instance_t *inst) {
    return !inst->loading.load() && !inst->pending_model.load() &&
           !inst->pending_cab[0].load() && !inst->pending_cab[1].load();
}

/* Let the loader finish, playing silent blocks meanwhile (time passes). */
static void settle(void *instance) {
    nam_instance_t *inst = (nam_instance_t *)instance;
    for (int i = 0; i < 2000 && !idle(inst); i++) {
        run_block(instance, -1, 0.0f);
        usleep(1000);
    }
    /* Flush the pipeline (the threaded path is one block behind). */
    for (int i = 0; i < 4; i++) {
        usleep(2900);
        run_block(instance, -1, 0.0f);
    }
    CHECK(idle(inst), "loader didn't settle");
}

/* Play an impulse and return the block that carries the response,
 * whichever of the next few blocks that is (threaded = one block late).
 * Blocks are paced like the hardware's (2.9 ms), so the worker mostly
 * keeps up; on a busy machine it can still miss a block, which drops the
 * impulse with it, so then play it again. */
static unsigned misses(void *inst) {
    return ((nam_instance_t *)inst)->misses.load(std::memory_order_relaxed);
}

static bool has_sound(const std::vector<float> &x) {
    float peak = 0;
    for (float v : x) peak = fmaxf(peak, fabsf(v));
    return peak > 1e-4f;
}

static std::vector<float> response(void *inst, int at, float amp) {
    std::vector<float> out;
    for (int attempt = 0; attempt < 10; attempt++) {
        unsigned before = misses(inst);
        usleep(2900);
        out = run_block(inst, at, amp);
        for (int i = 0; i < 3 && !has_sound(out); i++) {
            usleep(2900);
            out = run_block(inst, -1, 0.0f);
        }
        if (has_sound(out) || misses(inst) == before) return out;
    }
    return out;
}

static int peak_at(const std::vector<float> &x) {
    int k = 0;
    for (int i = 1; i < (int)x.size(); i++)
        if (fabsf(x[i]) > fabsf(x[k])) k = i;
    return k;
}

/* create/destroy run on a normal thread in Schwung, not the callback:
 * frees there don't count. */
static void destroy(void *inst) {
    stub::audio_thread_set = false;
    api->destroy_instance(inst);
    stub::audio_thread_set = true;
}

static std::string param(void *inst, const char *key) {
    char buf[8192];
    int n = api->get_param(inst, key, buf, sizeof(buf));
    return n >= 0 ? std::string(buf, std::min(n, (int)sizeof(buf) - 1)) : std::string("<none>");
}

static void *make_instance() {
    void *inst = api->create_instance(g_dir.c_str(), nullptr);
    assert(inst);
    /* unity gain both sides: knob 2/3 is 0 dB */
    api->set_param(inst, "input_level", "0.666667");
    api->set_param(inst, "output_level", "0.666667");
    settle(inst);
    return inst;
}

static const float TOL = 2.5f / 32767.0f;

static void test_defaults_and_cab_switch() {
    void *inst = make_instance();
    nam_instance_t *ni = (nam_instance_t *)inst;
    CHECK(param(inst, "model_name") == "a", "first model is a, got %s", param(inst, "model_name").c_str());
    CHECK(param(inst, "cab_index") == "0", "first cab, got %s", param(inst, "cab_index").c_str());

    std::vector<float> y = response(inst, 10, 0.25f);
    CHECK(peak_at(y) == 10 && fabsf(y[10] - 0.25f) < TOL, "identity cab: peak %d = %f", peak_at(y), y[peak_at(y)]);

    api->set_param(inst, "cab_index", "1");
    settle(inst);
    y = response(inst, 10, 0.25f);
    CHECK(peak_at(y) == 15 && fabsf(y[15] - 0.125f) < TOL, "d5 cab: peak %d = %f", peak_at(y), y[peak_at(y)]);

    api->set_param(inst, "cab_index", "-1");
    settle(inst);
    CHECK(ni->cab[0] == nullptr, "None leaves no convolver");
    CHECK(param(inst, "cab_name") == "None", "None by name, got %s", param(inst, "cab_name").c_str());
    y = response(inst, 10, 0.25f);
    CHECK(peak_at(y) == 10 && fabsf(y[10] - 0.25f) < TOL, "no cab: peak %d = %f", peak_at(y), y[peak_at(y)]);

    destroy(inst);
}

static void test_model_switch_and_bad_model() {
    void *inst = make_instance();
    api->set_param(inst, "cab_index", "-1");
    api->set_param(inst, "model_index", "1");   /* b: gain 0.5 */
    settle(inst);
    std::vector<float> y = response(inst, 20, 0.5f);
    CHECK(fabsf(y[20] - 0.25f) < TOL, "model b halves: %f", y[20]);

    api->set_param(inst, "model_index", "2");   /* c-bad: fails to load */
    settle(inst);
    y = response(inst, 20, 0.5f);
    CHECK(fabsf(y[20] - 0.25f) < TOL, "a failed load keeps b playing: %f", y[20]);
    destroy(inst);
}

/* Requests faster than loads finish, interleaved with audio: the last one
 * wins, nothing is freed on the audio thread, nothing leaks. */
static void test_request_storm() {
    void *inst = make_instance();
    for (int i = 0; i < 200; i++) {
        char v[8];
        snprintf(v, sizeof(v), "%d", i % 2);
        api->set_param(inst, "cab_index", v);
        if (i % 7 == 0) api->set_param(inst, "model_index", (i / 7) % 2 ? "1" : "0");
        run_block(inst, i % FRAMES_PER_BLOCK, 0.1f);
        if (i % 3 == 0) usleep(500);
    }
    api->set_param(inst, "model_index", "1");
    api->set_param(inst, "cab_index", "1");
    settle(inst);
    std::vector<float> y = response(inst, 10, 0.5f);
    CHECK(peak_at(y) == 15 && fabsf(y[15] - 0.125f) < TOL, "last request wins: peak %d = %f", peak_at(y), y[peak_at(y)]);
    CHECK(stub::live.load() <= 1 + RETIRE_SLOTS, "models alive: %d", stub::live.load());
    destroy(inst);
}

static void test_state_round_trip() {
    void *a = make_instance();
    api->set_param(a, "model_index", "1");
    api->set_param(a, "cab_index", "1");
    settle(a);
    std::string state = param(a, "state");

    void *b = make_instance();
    api->set_param(b, "state", state.c_str());
    settle(b);
    CHECK(param(b, "model_name") == "b", "model restored: %s", param(b, "model_name").c_str());
    CHECK(param(b, "cab_index") == "1", "cab restored: %s", param(b, "cab_index").c_str());
    std::vector<float> ya = response(a, 30, 0.5f), yb = response(b, 30, 0.5f);
    CHECK(fabsf(ya[35] - yb[35]) < TOL && fabsf(yb[35] - 0.125f) < TOL, "same sound: %f vs %f", ya[35], yb[35]);

    /* A saved None must win over the default first cab */
    api->set_param(a, "cab_index", "-1");
    settle(a);
    state = param(a, "state");
    void *c = make_instance();
    api->set_param(c, "state", state.c_str());
    settle(c);
    CHECK(param(c, "cab_index") == "-1", "None restored: %s", param(c, "cab_index").c_str());

    destroy(a);
    destroy(b);
    destroy(c);
}

/* A 48 kHz IR is resampled: its 2 ms delay stays 2 ms (88 samples at
 * 44.1 kHz, not 96), and an IR over MAX_IR_LEN is cut to it. */
static void test_resample_and_cap() {
    void *inst = make_instance();
    nam_instance_t *ni = (nam_instance_t *)inst;
    api->set_param(inst, "cab_index", "2");
    settle(inst);
    std::vector<float> y = response(inst, 0, 0.5f);
    double sum = 0;
    for (float v : y) sum += v;
    CHECK(peak_at(y) == 88, "48 kHz IR: peak at %d", peak_at(y));
    CHECK(fabs(sum - 0.5) < 0.005, "48 kHz IR keeps its gain: sum %f, want 0.5", sum);

    api->set_param(inst, "cab_index", "3");
    settle(inst);
    CHECK(ni->cab[0] && ni->cab[0]->parts == MAX_IR_LEN / CAB_BLOCK, "long IR capped: %d partitions",
          ni->cab[0] ? ni->cab[0]->parts : -1);
    destroy(inst);
}

/* A2 quality reaches the running model, and a model loaded later. */
static void test_quality() {
    void *inst = make_instance();
    nam_instance_t *ni = (nam_instance_t *)inst;
    api->set_param(inst, "quality", "0.5");
    settle(inst);
    CHECK(ni->model && fabsf(ni->model->quality - 0.5f) < 1e-6f, "running model at 0.5");
    api->set_param(inst, "model_index", "1");
    settle(inst);
    CHECK(ni->model && fabsf(ni->model->quality - 0.5f) < 1e-6f, "new model loads at 0.5");
    CHECK(param(inst, "quality") == "0.50", "quality reads back: %s", param(inst, "quality").c_str());
    destroy(inst);
}

/* After ~1 s of silence the model and cab are skipped; the first sound
 * wakes them, and a load that lands meanwhile is still taken. */
static void test_smart_bypass() {
    void *inst = make_instance();
    nam_instance_t *ni = (nam_instance_t *)inst;
    for (int i = 0; i < SILENT_BLOCKS_TO_BYPASS + 10; i++) run_block(inst, -1, 0.0f);
    CHECK(ni->silent_blocks == SILENT_BLOCKS_TO_BYPASS, "bypassing after silence");
    api->set_param(inst, "cab_index", "1");
    settle(inst);   /* silent blocks: still bypassed, but the cab is taken */
    std::vector<float> y = response(inst, 10, 0.25f);
    CHECK(peak_at(y) == 15 && fabsf(y[15] - 0.125f) < TOL, "wakes with the new cab: peak %d = %f",
          peak_at(y), y[peak_at(y)]);
    CHECK(ni->silent_blocks < 5, "sound resets the count (%d)", ni->silent_blocks);

    api->set_param(inst, "smart_bypass", "0");
    for (int i = 0; i < SILENT_BLOCKS_TO_BYPASS + 10; i++) run_block(inst, -1, 0.0f);
    CHECK(ni->silent_blocks == 0, "off: never bypasses");
    destroy(inst);
}

/* A model that puts out a constant level on silence fades to zero before
 * the bypass cuts in, instead of stepping to zero. */
static void test_smart_bypass_fade() {
    void *inst = make_instance();
    nam_instance_t *ni = (nam_instance_t *)inst;
    api->set_param(inst, "threaded", "0");   /* no missed blocks */
    api->set_param(inst, "cab_index", "-1");
    settle(inst);
    const float level = 0.01f;   /* -40 dBFS */
    stub::dc = level;
    std::vector<float> out;
    for (int i = 0; i < SILENT_BLOCKS_TO_BYPASS + 10; i++) {
        std::vector<float> y = run_block(inst, -1, 0.0f);
        out.insert(out.end(), y.begin(), y.end());
    }
    stub::dc = 0.0f;
    CHECK(ni->silent_blocks == SILENT_BLOCKS_TO_BYPASS, "bypassing after silence");
    CHECK(fabsf(out[0] - level) < TOL, "the level plays before the fade (%f)", out[0]);
    CHECK(out.back() == 0.0f, "silent once bypassed (%f)", out.back());
    float step = 0;
    for (size_t i = 1; i < out.size(); i++) step = fmaxf(step, fabsf(out[i] - out[i - 1]));
    CHECK(step < 2.5f / 32767.0f, "fades without a step (largest %f)", step);
    destroy(inst);
}

/* Models one folder down list as "folder/name" and restore by that name. */
static void test_subfolders() {
    void *inst = make_instance();
    std::string list = param(inst, "model_list");
    CHECK(list.find("\"z-sub/q\"") != std::string::npos, "subfolder model listed: %s", list.c_str());
    api->set_param(inst, "model_index", "3");
    settle(inst);
    CHECK(param(inst, "model_name") == "z-sub/q", "named by folder: %s", param(inst, "model_name").c_str());
    std::string state = param(inst, "state");
    void *b = make_instance();
    api->set_param(b, "state", state.c_str());
    settle(b);
    CHECK(param(b, "model_name") == "z-sub/q", "restored by name: %s", param(b, "model_name").c_str());
    destroy(inst);
    destroy(b);
}

/* Threaded (the default) plays the model one block late; inline plays it
 * in the same block. Switching mid-stream keeps the sound. */
static void test_threaded() {
    void *inst = make_instance();
    nam_instance_t *ni = (nam_instance_t *)inst;
    CHECK(ni->worker_started && ni->running_threaded, "threaded by default");
    api->set_param(inst, "cab_index", "-1");
    settle(inst);
    std::vector<float> y;
    for (int attempt = 0; attempt < 10; attempt++) {  /* again if the worker missed it */
        unsigned before = misses(inst);
        usleep(2900);
        y = run_block(inst, 10, 0.25f);
        if (misses(inst) == before) break;
    }
    CHECK(fabsf(y[10]) < TOL, "threaded: nothing in the same block (%f)", y[10]);
    std::vector<float> y2 = run_block(inst, -1, 0.0f);
    for (int i = 0; i < 50 && fabsf(y2[10]) < TOL; i++) { usleep(200); y2 = run_block(inst, -1, 0.0f); }
    CHECK(fabsf(y2[10] - 0.25f) < TOL, "threaded: one block later (%f)", y2[10]);

    api->set_param(inst, "threaded", "0");
    settle(inst);
    CHECK(!ni->running_threaded, "switched to inline");
    y = run_block(inst, 10, 0.25f);
    CHECK(fabsf(y[10] - 0.25f) < TOL, "inline: same block (%f)", y[10]);
    destroy(inst);
}

/* Response of both channels to an impulse of amp at sample at. */
static void stereo_response(void *inst, int at, float amp, std::vector<float> *l, std::vector<float> *r) {
    for (int attempt = 0; attempt < 10; attempt++) {
        unsigned before = misses(inst);
        for (int tries = 0; tries < 4; tries++) {
            usleep(2900);
            *l = run_block_stereo(inst, tries == 0 ? at : -1, amp, r);
            if (has_sound(*l) || has_sound(*r)) return;
        }
        if (misses(inst) == before) return;
    }
}

/* Cab A = identity, Cab B = 5 samples late at half level. Impulse 0.25 at
 * sample 10: A answers 0.25 at 10, B answers 0.125 at 15. */
static void test_dual_cab() {
    void *inst = make_instance();
    nam_instance_t *ni = (nam_instance_t *)inst;
    api->set_param(inst, "smart_bypass", "0");
    std::vector<float> l, r;

    /* B None: mono, both channels the same, as before Cab B existed */
    stereo_response(inst, 10, 0.25f, &l, &r);
    CHECK(fabsf(l[10] - 0.25f) < TOL && fabsf(r[10] - 0.25f) < TOL, "B None: mono (%f, %f)", l[10], r[10]);
    CHECK(param(inst, "cab_b_name") == "None", "B starts as None: %s", param(inst, "cab_b_name").c_str());

    api->set_param(inst, "cab_b_index", "1");
    settle(inst);
    CHECK(ni->cab[1] != nullptr, "B loaded");
    stereo_response(inst, 10, 0.25f, &l, &r);
    CHECK(fabsf(l[10] - 0.25f) < TOL && fabsf(l[15]) < TOL, "width 1: A left (%f, %f)", l[10], l[15]);
    CHECK(fabsf(r[15] - 0.125f) < TOL && fabsf(r[10]) < TOL, "width 1: B right (%f, %f)", r[15], r[10]);

    api->set_param(inst, "cab_width", "0");
    settle(inst);
    stereo_response(inst, 10, 0.25f, &l, &r);
    CHECK(fabsf(l[10] - 0.125f) < TOL && fabsf(l[15] - 0.0625f) < TOL, "width 0: average left (%f, %f)", l[10], l[15]);
    CHECK(fabsf(r[10] - l[10]) < TOL && fabsf(r[15] - l[15]) < TOL, "width 0: same right");

    api->set_param(inst, "cab_width", "1");
    api->set_param(inst, "cab_blend", "0");
    settle(inst);
    stereo_response(inst, 10, 0.25f, &l, &r);
    CHECK(fabsf(l[10] - 0.25f) < TOL && fabsf(r[15]) < TOL, "blend 0: only A (%f, %f)", l[10], r[15]);
    api->set_param(inst, "cab_blend", "1");
    settle(inst);
    stereo_response(inst, 10, 0.25f, &l, &r);
    CHECK(fabsf(l[10]) < TOL && fabsf(r[15] - 0.125f) < TOL, "blend 1: only B (%f, %f)", l[10], r[15]);

    api->set_param(inst, "cab_blend", "0.5");
    api->set_param(inst, "cab_b_phase", "1");
    settle(inst);
    stereo_response(inst, 10, 0.25f, &l, &r);
    CHECK(fabsf(r[15] + 0.125f) < TOL && fabsf(l[10] - 0.25f) < TOL, "phase B inverts B only (%f, %f)", r[15], l[10]);
    api->set_param(inst, "cab_b_phase", "0");

    /* Align: the 48 kHz cab starts 2 ms late; aligned it starts at once */
    api->set_param(inst, "cab_b_index", "2");
    settle(inst);
    stereo_response(inst, 10, 0.25f, &l, &r);
    CHECK(fabsf(r[10 + 88]) > 0.05f, "unaligned B: 88 samples late (%f)", r[98]);
    api->set_param(inst, "cab_align", "1");
    settle(inst);
    stereo_response(inst, 10, 0.25f, &l, &r);
    int pk = peak_at(r);
    CHECK(pk >= 10 && pk <= 10 + 2 * ALIGN_PREROLL + 2, "aligned B starts with A: peak at %d", pk);

    /* State: B, blend, width, phases and align come back */
    api->set_param(inst, "cab_blend", "0.3");
    api->set_param(inst, "cab_width", "0.7");
    api->set_param(inst, "cab_a_phase", "1");
    std::string state = param(inst, "state");
    void *b = make_instance();
    api->set_param(b, "state", state.c_str());
    settle(b);
    CHECK(param(b, "cab_b_index") == "2", "B restored: %s", param(b, "cab_b_index").c_str());
    CHECK(param(b, "cab_blend") == "0.30" && param(b, "cab_width") == "0.70", "blend/width restored");
    CHECK(param(b, "cab_a_phase") == "1" && param(b, "cab_align") == "1", "phase/align restored");

    /* A state from before Cab B leaves B alone (None) */
    void *c = make_instance();
    api->set_param(c, "state", "{\"input_level\":0.6667,\"cab_index\":1,\"cab_name\":\"d5\"}");
    settle(c);
    CHECK(param(c, "cab_b_index") == "-1", "old state: B stays None (%s)", param(c, "cab_b_index").c_str());

    destroy(inst);
    destroy(b);
    destroy(c);
}

/* A cab that fails to load leaves the old one playing, and its name and
 * index showing: for A and for B, and in the saved state. */
static void test_bad_cab_keeps_name() {
    void *inst = make_instance();
    nam_instance_t *ni = (nam_instance_t *)inst;
    api->set_param(inst, "model_index", "0");
    api->set_param(inst, "cab_index", "1");
    settle(inst);
    CHECK(param(inst, "cab_name") == "d5", "d5 first: %s", param(inst, "cab_name").c_str());

    api->set_param(inst, "cab_index", "4");
    settle(inst);
    CHECK(param(inst, "cab_name") == "d5", "bad cab: name stays d5, got %s", param(inst, "cab_name").c_str());
    CHECK(param(inst, "cab_index") == "1", "bad cab: index stays 1, got %s", param(inst, "cab_index").c_str());
    std::vector<float> y = response(inst, 10, 0.25f);
    CHECK(peak_at(y) == 15 && fabsf(y[15] - 0.125f) < TOL, "bad cab: d5 still plays, peak %d = %f",
          peak_at(y), y[peak_at(y)]);
    CHECK(param(inst, "state").find("\"cab_name\":\"d5\"") != std::string::npos,
          "bad cab: state saves d5: %s", param(inst, "state").c_str());

    /* From None, a failure goes back to None */
    api->set_param(inst, "cab_b_index", "4");
    settle(inst);
    CHECK(param(inst, "cab_b_name") == "None", "bad cab B: stays None, got %s", param(inst, "cab_b_name").c_str());
    CHECK(param(inst, "cab_b_index") == "-1", "bad cab B: index -1, got %s", param(inst, "cab_b_index").c_str());
    CHECK(ni->cab[1] == nullptr, "bad cab B: no convolver");

    /* A good request after a failure shows and plays the new cab */
    api->set_param(inst, "cab_index", "4");
    api->set_param(inst, "cab_index", "0");
    settle(inst);
    CHECK(param(inst, "cab_name") == "d0", "after bad, d0: %s", param(inst, "cab_name").c_str());
    y = response(inst, 10, 0.25f);
    CHECK(peak_at(y) == 10 && fabsf(y[10] - 0.25f) < TOL, "after bad, d0 plays: peak %d = %f",
          peak_at(y), y[peak_at(y)]);
    destroy(inst);
}

/* Destroy right after a request, with the loader still busy. */
static void test_destroy_mid_load() {
    void *inst = api->create_instance(g_dir.c_str(), nullptr);
    api->set_param(inst, "model_index", "1");
    api->set_param(inst, "cab_index", "1");
    destroy(inst);
}

int main() {
    make_module_dir();
    static host_api_v1_t host;
    memset(&host, 0, sizeof(host));
    host.log = test_log;
    stub::audio_thread = pthread_self();
    stub::audio_thread_set = true;
    api = move_audio_fx_init_v2(&host);

    test_defaults_and_cab_switch();
    test_model_switch_and_bad_model();
    test_request_storm();
    test_state_round_trip();
    test_destroy_mid_load();
    test_resample_and_cap();
    test_quality();
    test_smart_bypass();
    test_smart_bypass_fade();
    test_subfolders();
    test_threaded();
    test_dual_cab();
    test_bad_cab_keeps_name();

    CHECK(stub::live.load() == 0, "models leaked: %d", stub::live.load());
    CHECK(stub::deleted_on_audio.load() == 0, "models freed on the audio thread: %d",
          stub::deleted_on_audio.load());

    if (failures) {
        fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    printf("ok\n");
    return 0;
}
