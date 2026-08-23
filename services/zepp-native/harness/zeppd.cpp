// zeppd — Zepp native-algorithm harness.
//
// Runs the ORIGINAL Zepp/Huami arm64 bionic shared libraries (libdataProcess.so,
// libreadiness.so, libHealthCare.so ...) under qemu-aarch64. All algorithm
// functions are reached by dlopen + dlsym on their C++-mangled symbols, so the
// harness needs no vendor headers and stays robust when symbols move between
// app versions. The x86 Python bridge drives one op per process:
//
//     qemu-aarch64 -L <sysroot> zeppd <op> <in.bin> <out.bin>
//
// Each op has its own little-endian binary in/out format (documented per op).
// Adding an algorithm = add one dispatch entry; nothing else changes.
//
// This file is intentionally dependency-free (only libdl + libc + the vendor
// .so). The vendor .so is NEVER committed — it is fetched at deploy time.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

// libc++ (__ndk1) std::vector<double> is 3 raw pointers {begin,end,cap}.
struct vecd { double* begin; double* end; double* cap; };

static void* g_data = nullptr;   // libdataProcess.so
static void* g_read = nullptr;   // libreadiness.so  (optional)
static void* g_hc   = nullptr;   // libHealthCare.so (optional)

static void* sym(void* lib, const char* name) {
    if (!lib) return nullptr;
    return dlsym(lib, name);
}

// ---- IO helpers -----------------------------------------------------------
static std::vector<uint8_t> read_file(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "zeppd: cannot open %s\n", path); exit(2); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> buf(n > 0 ? n : 0);
    if (n > 0 && fread(buf.data(), 1, n, f) != (size_t)n) { fclose(f); exit(2); }
    fclose(f);
    return buf;
}
struct Reader {
    const uint8_t* p; const uint8_t* end;
    Reader(const std::vector<uint8_t>& b) : p(b.data()), end(b.data() + b.size()) {}
    int32_t i32() { int32_t v; memcpy(&v, p, 4); p += 4; return v; }
    double  f64() { double v; memcpy(&v, p, 8); p += 8; return v; }
    void bytes(void* dst, size_t n) { memcpy(dst, p, n); p += n; }
    bool has(size_t n) const { return (size_t)(end - p) >= n; }
};
struct Writer {
    std::vector<uint8_t> b;
    void i32(int32_t v) { b.insert(b.end(), (uint8_t*)&v, (uint8_t*)&v + 4); }
    void f64(double v)  { b.insert(b.end(), (uint8_t*)&v, (uint8_t*)&v + 8); }
    void bytes(const void* d, size_t n) { b.insert(b.end(), (const uint8_t*)d, (const uint8_t*)d + n); }
    void save(const char* path) {
        FILE* f = fopen(path, "wb"); if (!f) exit(2);
        fwrite(b.data(), 1, b.size(), f); fclose(f);
    }
};

// ===========================================================================
// op: info  — report which algorithm symbols resolved (for the API to advertise
// which algos are live given the .so set that was fetched).
// in : (ignored)   out: int32 count; per entry: int32 namelen, name bytes, int32 present(0/1)
// ===========================================================================
static const char* PROBE[] = {
    "_ZN11DataProcessC1Ev",
    "_ZN11DataProcess8initDataEP10PersonInfoiPhiS2_iS2_i",
    "_ZN11DataProcess10initHRDataEPhiS0_i",
    "_ZN11DataProcess11processDataEv",
    "_ZN11DataProcess7getDataER9SleepInfoR9StepsInfo",
    "_ZN11DataProcess12getSleepDataER9SleepInfo",
    "_ZN11DataProcess21setRemDetectionStatusEi",
    "_ZN14HeartRateClassC1Ev",
    "_ZN14HeartRateClass17setSampleIntervalEi",
    "_ZN14HeartRateClass11sleep_stageEP8dataItemRNSt6__ndk16vectorIdNS2_9allocatorIdEEEEiii",
    "_ZN10SleepClass13getStageSleepEP8dataItemiii",
    // readiness / healthcare (present only when those .so are fetched)
    "crRunReadinessAlgo",
    "alg_readiness_dynamic_process",
    "calculate_sleep_score",
    "getHRVScore",
    "getHRVRmssd",
    nullptr,
};
static int op_info(Reader&, Writer& w) {
    int count = 0; for (const char** s = PROBE; *s; ++s) count++;
    w.i32(count);
    for (const char** s = PROBE; *s; ++s) {
        void* p = sym(g_data, *s);
        if (!p) p = sym(g_read, *s);
        if (!p) p = sym(g_hc, *s);
        int32_t namelen = (int32_t)strlen(*s);
        w.i32(namelen); w.bytes(*s, namelen); w.i32(p ? 1 : 0);
    }
    return 0;
}

// ===========================================================================
// op: hr_stage — drive HeartRateClass::sleep_stage directly on a raw per-minute
// HR vector (+ activity). This is the low-level stager (bypasses DataProcess
// preprocessing / SleepClass post-processing). Kept for de-risk + comparison.
//
// in : int32 N; per night: int32 nlen,start,stop,remflag; nlen f64 HR; nlen u8 act
// out: int32 N; per night: int32 nlen; nlen u8 stage (5=Deep,4=Light,8=REM,7=Awake,0=none)
// ===========================================================================
typedef void (*fn_ctor)(void*);
typedef void (*fn_ivoid)(void*, int);
typedef void (*fn_stage)(void*, uint8_t*, void*, int, int); // this, dataItem*, vecd&, start, stop
static int op_hr_stage(Reader& r, Writer& w) {
    auto ctor  = (fn_ctor) sym(g_data, "_ZN14HeartRateClassC1Ev");
    auto setiv = (fn_ivoid)sym(g_data, "_ZN14HeartRateClass17setSampleIntervalEi");
    auto stage = (fn_stage)sym(g_data,
        "_ZN14HeartRateClass11sleep_stageEP8dataItemRNSt6__ndk16vectorIdNS2_9allocatorIdEEEEiii");
    if (!ctor || !setiv || !stage) { fprintf(stderr, "zeppd: hr_stage symbols missing\n"); return 3; }

    int32_t N = r.i32();
    w.i32(N);
    for (int k = 0; k < N; ++k) {
        int32_t nlen = r.i32(), start = r.i32(), stop = r.i32(), remflag = r.i32();
        std::vector<double> hr(nlen);
        std::vector<uint8_t> act(nlen);
        for (int i = 0; i < nlen; ++i) hr[i] = r.f64();
        r.bytes(act.data(), nlen);

        std::vector<uint8_t> obj(0x1000, 0);
        ctor(obj.data());
        setiv(obj.data(), 1);
        *(int*)(obj.data() + 0x450) = remflag ? 1 : 0;      // rem-detection flag
        vecd v{ hr.data(), hr.data() + nlen, hr.data() + nlen };
        // mirror the HR vector into the object slot the old harness used
        *(double**)(obj.data() + 0x88) = hr.data();
        *(double**)(obj.data() + 0x90) = hr.data() + nlen;
        *(double**)(obj.data() + 0x98) = hr.data() + nlen;

        std::vector<uint8_t> di((size_t)nlen * 8, 0);
        for (int i = 0; i < nlen; ++i) { di[i * 8] = 0; di[i * 8 + 2] = act[i]; }
        if (stop > start + 1 && start >= 0 && stop < nlen)
            stage(obj.data(), di.data(), &v, start, stop);

        std::vector<uint8_t> out(nlen);
        for (int i = 0; i < nlen; ++i) out[i] = di[i * 8];
        w.i32(nlen); w.bytes(out.data(), nlen);
    }
    return 0;
}

// ===========================================================================
// op: sleep_full — the FAITHFUL app pipeline: DataProcess::{initData, initHRData,
// processData, getData}. This runs the vendor preprocessing (HR baseline
// normalization etc.) so Deep/REM are recovered, unlike the raw hr_stage path.
//
// Struct facts (SLEEPINFO_LAYOUT.md, Ghidra-confirmed):
//   sizeof(DataProcess)=0x1348; dataItem buf ptr @dp+0x08, count @dp+0x18 (stride 8,
//   mode byte @+0); hypnogram linked list head @SleepInfo+0xb0, node {start@0,stop@4,
//   mode@8,next@0x18} 32 bytes. sizeof(SleepInfo)~0xd8, StepsInfo~0xa0.
//
// PersonInfo (20 bytes): [gender,height,weight,age,goal] int32.
// algo record = 7 bytes/min (INPUT_SPEC): [mode,activity,step,retain,posture,dp,rem].
//
// in : int32 N; per night:
//        5*int32 person; int32 remflag;
//        int32 lp; lp bytes algo_prev; int32 lt; lt bytes algo_target;
//        int32 ln; ln bytes algo_next;
//        int32 hp; hp bytes hr_prev;   int32 ht; ht bytes hr_target;
// out: int32 N; per night: int32 count,today; count u8 modes;
//        int32 nseg; per seg int32 start,stop,mode
// ===========================================================================
typedef void (*fn_init)(void*, void*, int, uint8_t*, int, uint8_t*, int, uint8_t*, int);
typedef void (*fn_inithr)(void*, uint8_t*, int, uint8_t*, int);
typedef void (*fn_void)(void*);
typedef void (*fn_get)(void*, void*, void*);
static int op_sleep_full(Reader& r, Writer& w) {
    auto ctor    = (fn_ctor)  sym(g_data, "_ZN11DataProcessC1Ev");
    auto initd   = (fn_init)  sym(g_data, "_ZN11DataProcess8initDataEP10PersonInfoiPhiS2_iS2_i");
    auto inithr  = (fn_inithr)sym(g_data, "_ZN11DataProcess10initHRDataEPhiS0_i");
    auto setrem  = (fn_ivoid) sym(g_data, "_ZN11DataProcess21setRemDetectionStatusEi");
    auto proc    = (fn_void)  sym(g_data, "_ZN11DataProcess11processDataEv");
    auto getd    = (fn_get)   sym(g_data, "_ZN11DataProcess7getDataER9SleepInfoR9StepsInfo");
    if (!ctor || !initd || !inithr || !proc || !getd) {
        fprintf(stderr, "zeppd: sleep_full symbols missing\n"); return 3;
    }

    int32_t N = r.i32();
    w.i32(N);
    for (int k = 0; k < N; ++k) {
        int32_t person[5];
        for (int i = 0; i < 5; ++i) person[i] = r.i32();
        int32_t remflag = r.i32();
        auto rdblk = [&](std::vector<uint8_t>& v) { int32_t n = r.i32(); v.resize(n); if (n) r.bytes(v.data(), n); };
        std::vector<uint8_t> a_prev, a_tgt, a_next, hr_prev, hr_tgt;
        rdblk(a_prev); rdblk(a_tgt); rdblk(a_next); rdblk(hr_prev); rdblk(hr_tgt);

        std::vector<uint8_t> dp(0x1348 + 0x40, 0);
        ctor(dp.data());
        if (setrem) setrem(dp.data(), remflag ? 1 : 0);
        initd(dp.data(), person, 10,
              a_prev.empty() ? nullptr : a_prev.data(), (int)a_prev.size(),
              a_tgt.data(), (int)a_tgt.size(),
              a_next.empty() ? nullptr : a_next.data(), (int)a_next.size());
        inithr(dp.data(),
               hr_prev.empty() ? nullptr : hr_prev.data(), (int)hr_prev.size(),
               hr_tgt.data(), (int)hr_tgt.size());
        proc(dp.data());

        std::vector<uint8_t> si(256, 0), sti(160, 0);
        getd(dp.data(), si.data(), sti.data());

        // per-minute modes from the dataItem buffer
        uint8_t* buf   = *(uint8_t**)(dp.data() + 0x08);
        int32_t  count = *(int32_t*)(dp.data() + 0x18);
        int32_t  today = *(int32_t*)(dp.data() + 0x1c);
        if (count < 0 || count > 20000) count = 0;   // guard against garbage
        w.i32(count); w.i32(today);
        std::vector<uint8_t> modes(count);
        for (int i = 0; i < count; ++i) modes[i] = buf ? buf[(size_t)i * 8] : 0;
        w.bytes(modes.data(), count);

        // segment linked list at SleepInfo+0xb0
        std::vector<int32_t> segs;
        void* node = *(void**)(si.data() + 0xb0);
        int guard = 0;
        while (node && guard++ < 100000) {
            int32_t st = ((int32_t*)node)[0];
            int32_t sp = ((int32_t*)node)[1];
            int32_t md = ((int32_t*)node)[2];
            segs.push_back(st); segs.push_back(sp); segs.push_back(md);
            node = *(void**)((char*)node + 0x18);
        }
        w.i32((int32_t)(segs.size() / 3));
        for (int32_t v : segs) w.i32(v);
    }
    return 0;
}

// ===========================================================================
// dispatch
// ===========================================================================
struct Op { const char* name; int (*fn)(Reader&, Writer&); };
static Op OPS[] = {
    { "info",       op_info },
    { "hr_stage",   op_hr_stage },
    { "sleep_full", op_sleep_full },
    { nullptr, nullptr },
};

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: zeppd <op> [in.bin] [out.bin]\n"); return 2; }
    const char* libdir = getenv("ZEPP_LIBDIR");
    std::string base = libdir ? libdir : ".";
    auto load = [&](const char* n) -> void* {
        std::string path = base + "/" + n;
        void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
        if (!h) h = dlopen(n, RTLD_NOW | RTLD_GLOBAL);   // fall back to LD_LIBRARY_PATH
        return h;
    };
    g_data = load("libdataProcess.so");
    g_read = load("libreadiness.so");    // optional
    g_hc   = load("libHealthCare.so");   // optional
    if (!g_data) { fprintf(stderr, "zeppd: cannot dlopen libdataProcess.so: %s\n", dlerror()); return 2; }

    const char* op = argv[1];
    std::vector<uint8_t> inbuf;
    if (argc >= 3) inbuf = read_file(argv[2]);
    Reader r(inbuf);
    Writer w;
    for (Op* o = OPS; o->name; ++o) {
        if (strcmp(o->name, op) == 0) {
            int rc = o->fn(r, w);
            if (argc >= 4) w.save(argv[3]);
            else { fwrite(w.b.data(), 1, w.b.size(), stdout); }
            return rc;
        }
    }
    fprintf(stderr, "zeppd: unknown op '%s'\n", op);
    return 2;
}
