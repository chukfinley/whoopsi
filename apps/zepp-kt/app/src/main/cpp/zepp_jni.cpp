// zepp_jni — JNI bridge to Zepp/Huami's ORIGINAL arm64 algorithm libraries.
//
// The vendor .so files are NOT shipped with this app. They are downloaded at
// runtime (see ZeppLibs.kt) into the app's private files dir and opened here
// with dlopen + dlsym on their C++-mangled symbols, so no vendor headers are
// needed and symbol moves between app versions stay recoverable.
//
// Struct layout facts come from services/zepp-native/harness/SLEEPINFO_LAYOUT.md
// (Ghidra-confirmed): DataProcess size 0x1348, dataItem buffer ptr @+0x08,
// minute count @+0x18, today size @+0x1c; SleepInfo scalars at 0x24..0x44 and
// the hypnogram linked list head at +0xb0 (node {start,stop,mode,...,next@0x18}).

#include <jni.h>
#include <android/log.h>
#include <dlfcn.h>
#include <cstring>
#include <string>
#include <vector>

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "zeppjni", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "zeppjni", __VA_ARGS__)

namespace {

void* g_data = nullptr;   // libdataProcess.so
void* g_read = nullptr;   // libreadiness.so
void* g_hc   = nullptr;   // libHealthCare.so

void* sym(void* lib, const char* name) { return lib ? dlsym(lib, name) : nullptr; }

// libc++ std::vector<double> == 3 raw pointers.
struct vecd { double* begin; double* end; double* cap; };

const char* PROBE[] = {
    "_ZN11DataProcessC1Ev",
    "_ZN11DataProcess8initDataEP10PersonInfoiPhiS2_iS2_i",
    "_ZN11DataProcess10initHRDataEPhiS0_i",
    "_ZN11DataProcess11processDataEv",
    "_ZN11DataProcess7getDataER9SleepInfoR9StepsInfo",
    "_ZN11DataProcess21setRemDetectionStatusEi",
    "_ZN14HeartRateClassC1Ev",
    "_ZN14HeartRateClass17setSampleIntervalEi",
    "_ZN14HeartRateClass11sleep_stageEP8dataItemRNSt6__ndk16vectorIdNS2_9allocatorIdEEEEiii",
    "calculate_sleep_score",
    "getHRVScore",
    nullptr,
};

typedef void (*fn_ctor)(void*);
typedef void (*fn_ivoid)(void*, int);
typedef void (*fn_void)(void*);
typedef void (*fn_init)(void*, void*, int, uint8_t*, int, uint8_t*, int, uint8_t*, int);
typedef void (*fn_inithr)(void*, uint8_t*, int, uint8_t*, int);
typedef void (*fn_get)(void*, void*, void*);
typedef void (*fn_stage)(void*, uint8_t*, void*, int, int);
struct score3 { float duration; float start; float waso; };
typedef score3 (*fn_score)(uint16_t, uint8_t, uint16_t, uint16_t, float);

std::vector<uint8_t> jbytes(JNIEnv* env, jbyteArray a) {
    std::vector<uint8_t> v;
    if (!a) return v;
    jsize n = env->GetArrayLength(a);
    v.resize(n);
    if (n) env->GetByteArrayRegion(a, 0, n, (jbyte*)v.data());
    return v;
}

}  // namespace

extern "C" {

JNIEXPORT jstring JNICALL
Java_dev_chuk_zeppsleep_ZeppNative_nativeOpen(JNIEnv* env, jobject, jstring jdir) {
    const char* dir = env->GetStringUTFChars(jdir, nullptr);
    std::string base(dir);
    env->ReleaseStringUTFChars(jdir, dir);

    auto load = [&](const char* n) -> void* {
        std::string p = base + "/" + n;
        void* h = dlopen(p.c_str(), RTLD_NOW | RTLD_GLOBAL);
        if (!h) LOGE("dlopen %s failed: %s", p.c_str(), dlerror());
        return h;
    };
    if (!g_data) g_data = load("libdataProcess.so");
    if (!g_read) g_read = load("libreadiness.so");
    if (!g_hc)   g_hc   = load("libHealthCare.so");

    std::string out;
    for (const char** s = PROBE; *s; ++s) {
        void* p = sym(g_data, *s);
        if (!p) p = sym(g_read, *s);
        if (!p) p = sym(g_hc, *s);
        out += *s;
        out += p ? "=1;" : "=0;";
    }
    return env->NewStringUTF(out.c_str());
}

/**
 * Faithful app pipeline: DataProcess::{initData, initHRData, processData, getData}.
 *
 * Returns an int[]:
 *   [0] count (minutes in the dataItem buffer)
 *   [1] today (tDataSize)
 *   [2..9] SleepInfo scalars: startSleep, stopSleep, totalSleepCnt, minutesOfRem,
 *          minutesOfNonRem, remCount, awakeCount, awakeCount2
 *   [10] nseg, then nseg*3 ints (start, stop, mode), then `count` mode bytes as ints.
 */
JNIEXPORT jintArray JNICALL
Java_dev_chuk_zeppsleep_ZeppNative_nativeSleepFull(
        JNIEnv* env, jobject, jintArray jperson, jint remflag,
        jbyteArray jap, jbyteArray jat, jbyteArray jan,
        jbyteArray jhp, jbyteArray jht) {
    auto ctor   = (fn_ctor)  sym(g_data, "_ZN11DataProcessC1Ev");
    auto initd  = (fn_init)  sym(g_data, "_ZN11DataProcess8initDataEP10PersonInfoiPhiS2_iS2_i");
    auto inithr = (fn_inithr)sym(g_data, "_ZN11DataProcess10initHRDataEPhiS0_i");
    auto setrem = (fn_ivoid) sym(g_data, "_ZN11DataProcess21setRemDetectionStatusEi");
    auto proc   = (fn_void)  sym(g_data, "_ZN11DataProcess11processDataEv");
    auto getd   = (fn_get)   sym(g_data, "_ZN11DataProcess7getDataER9SleepInfoR9StepsInfo");
    if (!ctor || !initd || !inithr || !proc || !getd) {
        LOGE("sleep_full: symbols missing");
        return nullptr;
    }

    int32_t person[5] = {1, 178, 75, 30, 8000};
    if (jperson && env->GetArrayLength(jperson) >= 5)
        env->GetIntArrayRegion(jperson, 0, 5, (jint*)person);

    std::vector<uint8_t> ap = jbytes(env, jap), at = jbytes(env, jat), an = jbytes(env, jan);
    std::vector<uint8_t> hp = jbytes(env, jhp), ht = jbytes(env, jht);

    std::vector<uint8_t> dp(0x1348 + 0x40, 0);
    ctor(dp.data());
    if (setrem) setrem(dp.data(), remflag ? 1 : 0);
    initd(dp.data(), person, 10,
          ap.empty() ? nullptr : ap.data(), (int)ap.size(),
          at.data(), (int)at.size(),
          an.empty() ? nullptr : an.data(), (int)an.size());
    inithr(dp.data(), hp.empty() ? nullptr : hp.data(), (int)hp.size(),
           ht.data(), (int)ht.size());
    proc(dp.data());

    std::vector<uint8_t> si(256, 0), sti(256, 0);
    getd(dp.data(), si.data(), sti.data());

    uint8_t* buf  = *(uint8_t**)(dp.data() + 0x08);
    int32_t count = *(int32_t*)(dp.data() + 0x18);
    int32_t today = *(int32_t*)(dp.data() + 0x1c);
    if (count < 0 || count > 20000) count = 0;

    auto si32 = [&](int off) { return *(int32_t*)(si.data() + off); };

    std::vector<int32_t> segs;
    void* node = *(void**)(si.data() + 0xb0);
    int guard = 0;
    while (node && guard++ < 100000) {
        segs.push_back(((int32_t*)node)[0]);
        segs.push_back(((int32_t*)node)[1]);
        segs.push_back(((int32_t*)node)[2]);
        node = *(void**)((char*)node + 0x18);
    }

    std::vector<jint> out;
    out.push_back(count);
    out.push_back(today);
    out.push_back(si32(0x24));   // startSleep
    out.push_back(si32(0x28));   // stopSleep
    out.push_back(si32(0x2c));   // totalSleepCnt
    out.push_back(si32(0x30));   // minutesOfRem
    out.push_back(si32(0x34));   // minutesOfNonRem
    out.push_back(si32(0x38));   // remCount
    out.push_back(si32(0x3c));   // awakeCount
    out.push_back(si32(0x44));   // awakeCount2
    out.push_back((jint)(segs.size() / 3));
    for (int32_t v : segs) out.push_back(v);
    for (int i = 0; i < count; ++i) out.push_back(buf ? buf[(size_t)i * 8] : 0);

    jintArray res = env->NewIntArray((jsize)out.size());
    env->SetIntArrayRegion(res, 0, (jsize)out.size(), out.data());
    return res;
}

/** Low-level HeartRateClass::sleep_stage on a known window. Returns per-minute codes. */
JNIEXPORT jintArray JNICALL
Java_dev_chuk_zeppsleep_ZeppNative_nativeHrStage(
        JNIEnv* env, jobject, jdoubleArray jhr, jbyteArray jact,
        jint start, jint stop, jint remflag) {
    auto ctor  = (fn_ctor) sym(g_data, "_ZN14HeartRateClassC1Ev");
    auto setiv = (fn_ivoid)sym(g_data, "_ZN14HeartRateClass17setSampleIntervalEi");
    auto stage = (fn_stage)sym(g_data,
        "_ZN14HeartRateClass11sleep_stageEP8dataItemRNSt6__ndk16vectorIdNS2_9allocatorIdEEEEiii");
    if (!ctor || !setiv || !stage) { LOGE("hr_stage: symbols missing"); return nullptr; }

    jsize n = env->GetArrayLength(jhr);
    std::vector<double> hr(n);
    env->GetDoubleArrayRegion(jhr, 0, n, hr.data());
    std::vector<uint8_t> act = jbytes(env, jact);
    act.resize(n, 0);

    std::vector<uint8_t> obj(0x1000, 0);
    ctor(obj.data());
    setiv(obj.data(), 1);
    *(int*)(obj.data() + 0x450) = remflag ? 1 : 0;
    vecd v{hr.data(), hr.data() + n, hr.data() + n};
    *(double**)(obj.data() + 0x88) = hr.data();
    *(double**)(obj.data() + 0x90) = hr.data() + n;
    *(double**)(obj.data() + 0x98) = hr.data() + n;

    std::vector<uint8_t> di((size_t)n * 8, 0);
    for (jsize i = 0; i < n; ++i) { di[i * 8] = 0; di[i * 8 + 2] = act[i]; }
    if (stop > start + 1 && start >= 0 && stop < n)
        stage(obj.data(), di.data(), &v, start, stop);

    std::vector<jint> out(n);
    for (jsize i = 0; i < n; ++i) out[i] = di[i * 8];
    jintArray res = env->NewIntArray(n);
    env->SetIntArrayRegion(res, 0, n, out.data());
    return res;
}

/**
 * libreadiness `calculate_sleep_score(sleepMinutes, age, wasoMinutes, wasoCount, startHour)`.
 * Returns the three raw subscores it produces: {durationScore, startScore, wasoFactor},
 * each 0..1 (disassembly-confirmed; the final blend lives in the Java caller).
 */
JNIEXPORT jfloatArray JNICALL
Java_dev_chuk_zeppsleep_ZeppNative_nativeSleepScore(
        JNIEnv* env, jobject, jint sleepMinutes, jint age,
        jint wasoMinutes, jint wasoCount, jfloat startHour) {
    auto f = (fn_score)sym(g_read, "calculate_sleep_score");
    if (!f) { LOGE("calculate_sleep_score missing"); return nullptr; }
    score3 s = f((uint16_t)sleepMinutes, (uint8_t)age,
                 (uint16_t)wasoMinutes, (uint16_t)wasoCount, (float)startHour);
    jfloat vals[3] = {s.duration, s.start, s.waso};
    jfloatArray res = env->NewFloatArray(3);
    env->SetFloatArrayRegion(res, 0, 3, vals);
    return res;
}

}  // extern "C"
