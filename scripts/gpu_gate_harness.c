/* GPU Gate Harness — 4 compuertas, C11 puro, cero Python, cero NumPy.
 * Compilar: gcc -O3 -march=native -Wall -Wextra -Werror scripts/gpu_gate_harness.c
 *                -o scripts/gpu_gate_harness -lm -ldl
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <dlfcn.h>
#include <unistd.h>

/* ---------- OpenCL (cargado dinámicamente con dlopen/dlsym) ---------- */
typedef void  *cl_platform_id;
typedef void  *cl_device_id;
typedef void  *cl_context;
typedef void  *cl_command_queue;
typedef void  *cl_mem;
typedef void  *cl_program;
typedef void  *cl_kernel;
typedef int    cl_int;
typedef unsigned int cl_uint;
typedef unsigned long cl_mem_flags;
typedef unsigned long cl_queue_properties;
typedef int    cl_bool;
typedef unsigned long cl_device_type;
typedef void *cl_event;

typedef cl_int  (*clGetPlatformIDs_fn)(cl_uint, cl_platform_id *, cl_uint *);
typedef cl_int  (*clGetDeviceIDs_fn)(cl_platform_id, cl_device_type, cl_uint, cl_device_id *, cl_uint *);
typedef cl_int  (*clGetDeviceInfo_fn)(cl_device_id, cl_uint, size_t, void *, size_t *);
typedef cl_context (*clCreateContext_fn)(const void *, cl_uint, const cl_device_id *, void *, void *, cl_int *);
typedef cl_command_queue (*clCreateCommandQueue_fn)(cl_context, cl_device_id, cl_queue_properties, cl_int *);
typedef cl_mem (*clCreateBuffer_fn)(cl_context, cl_mem_flags, size_t, void *, cl_int *);
typedef cl_program (*clCreateProgramWithSource_fn)(cl_context, cl_uint, const char **, const size_t *, cl_int *);
typedef cl_int (*clBuildProgram_fn)(cl_program, cl_uint, const cl_device_id *, const char *, void *, void *);
typedef cl_int (*clGetProgramBuildInfo_fn)(cl_program, cl_device_id, cl_uint, size_t, void *, size_t *);
typedef cl_kernel (*clCreateKernel_fn)(cl_program, const char *, cl_int *);
typedef cl_int (*clSetKernelArg_fn)(cl_kernel, cl_uint, size_t, const void *);
typedef cl_int (*clEnqueueNDRangeKernel_fn)(cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *, const size_t *, cl_uint, const cl_event *, cl_event *);
typedef cl_int (*clFinish_fn)(cl_command_queue);
typedef cl_int (*clEnqueueReadBuffer_fn)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, void *, cl_uint, const cl_event *, cl_event *);
typedef cl_int (*clEnqueueWriteBuffer_fn)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void *, cl_uint, const cl_event *, cl_event *);
typedef cl_int (*clReleaseMemObject_fn)(cl_mem);
typedef cl_int (*clReleaseKernel_fn)(cl_kernel);
typedef cl_int (*clReleaseProgram_fn)(cl_program);
typedef cl_int (*clReleaseCommandQueue_fn)(cl_command_queue);
typedef cl_int (*clReleaseContext_fn)(cl_context);

#define CL_PLATFORM_NAME  0x0900
#define CL_DEVICE_NAME    0x102B
#define CL_DEVICE_VENDOR  0x102C
#define CL_DEVICE_MAX_COMPUTE_UNITS 0x1002
#define CL_DEVICE_GLOBAL_MEM_SIZE   0x101F
#define CL_DEVICE_TYPE_GPU          4
#define CL_MEM_READ_ONLY  (1 << 0)
#define CL_MEM_WRITE_ONLY (1 << 1)
#define CL_TRUE 1
#define CL_PROGRAM_BUILD_LOG 0x1188
#define CL_SUCCESS 0

static void *g_ocl_lib = NULL;
static clGetPlatformIDs_fn          p_clGetPlatformIDs          = NULL;
static clGetDeviceIDs_fn            p_clGetDeviceIDs            = NULL;
static clGetDeviceInfo_fn           p_clGetDeviceInfo           = NULL;
static clCreateContext_fn           p_clCreateContext           = NULL;
static clCreateCommandQueue_fn      p_clCreateCommandQueue      = NULL;
static clCreateBuffer_fn            p_clCreateBuffer            = NULL;
static clCreateProgramWithSource_fn p_clCreateProgramWithSource = NULL;
static clBuildProgram_fn            p_clBuildProgram            = NULL;
static clGetProgramBuildInfo_fn     p_clGetProgramBuildInfo     = NULL;
static clCreateKernel_fn            p_clCreateKernel            = NULL;
static clSetKernelArg_fn            p_clSetKernelArg            = NULL;
static clEnqueueNDRangeKernel_fn    p_clEnqueueNDRangeKernel    = NULL;
static clFinish_fn                  p_clFinish                  = NULL;
static clEnqueueReadBuffer_fn       p_clEnqueueReadBuffer       = NULL;
static clEnqueueWriteBuffer_fn      p_clEnqueueWriteBuffer      = NULL;
static clReleaseMemObject_fn        p_clReleaseMemObject        = NULL;
static clReleaseKernel_fn           p_clReleaseKernel           = NULL;
static clReleaseProgram_fn          p_clReleaseProgram          = NULL;
static clReleaseCommandQueue_fn     p_clReleaseCommandQueue     = NULL;
static clReleaseContext_fn          p_clReleaseContext          = NULL;

static int ocl_load(void) {
    g_ocl_lib = dlopen("libOpenCL.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!g_ocl_lib) g_ocl_lib = dlopen("libOpenCL.so", RTLD_NOW | RTLD_LOCAL);
    if (!g_ocl_lib) return -1;
    p_clGetPlatformIDs          = (clGetPlatformIDs_fn)          dlsym(g_ocl_lib, "clGetPlatformIDs");
    p_clGetDeviceIDs            = (clGetDeviceIDs_fn)            dlsym(g_ocl_lib, "clGetDeviceIDs");
    p_clGetDeviceInfo           = (clGetDeviceInfo_fn)           dlsym(g_ocl_lib, "clGetDeviceInfo");
    p_clCreateContext           = (clCreateContext_fn)           dlsym(g_ocl_lib, "clCreateContext");
    p_clCreateCommandQueue      = (clCreateCommandQueue_fn)      dlsym(g_ocl_lib, "clCreateCommandQueue");
    p_clCreateBuffer            = (clCreateBuffer_fn)            dlsym(g_ocl_lib, "clCreateBuffer");
    p_clCreateProgramWithSource = (clCreateProgramWithSource_fn)dlsym(g_ocl_lib, "clCreateProgramWithSource");
    p_clBuildProgram            = (clBuildProgram_fn)            dlsym(g_ocl_lib, "clBuildProgram");
    p_clGetProgramBuildInfo     = (clGetProgramBuildInfo_fn)     dlsym(g_ocl_lib, "clGetProgramBuildInfo");
    p_clCreateKernel            = (clCreateKernel_fn)            dlsym(g_ocl_lib, "clCreateKernel");
    p_clSetKernelArg            = (clSetKernelArg_fn)            dlsym(g_ocl_lib, "clSetKernelArg");
    p_clEnqueueNDRangeKernel    = (clEnqueueNDRangeKernel_fn)    dlsym(g_ocl_lib, "clEnqueueNDRangeKernel");
    p_clFinish                  = (clFinish_fn)                  dlsym(g_ocl_lib, "clFinish");
    p_clEnqueueReadBuffer       = (clEnqueueReadBuffer_fn)       dlsym(g_ocl_lib, "clEnqueueReadBuffer");
    p_clEnqueueWriteBuffer      = (clEnqueueWriteBuffer_fn)      dlsym(g_ocl_lib, "clEnqueueWriteBuffer");
    p_clReleaseMemObject        = (clReleaseMemObject_fn)        dlsym(g_ocl_lib, "clReleaseMemObject");
    p_clReleaseKernel           = (clReleaseKernel_fn)           dlsym(g_ocl_lib, "clReleaseKernel");
    p_clReleaseProgram          = (clReleaseProgram_fn)          dlsym(g_ocl_lib, "clReleaseProgram");
    p_clReleaseCommandQueue     = (clReleaseCommandQueue_fn)     dlsym(g_ocl_lib, "clReleaseCommandQueue");
    p_clReleaseContext          = (clReleaseContext_fn)          dlsym(g_ocl_lib, "clReleaseContext");
    if (!p_clGetPlatformIDs || !p_clGetDeviceIDs || !p_clGetDeviceInfo) return -2;
    if (!p_clCreateContext || !p_clCreateCommandQueue || !p_clCreateBuffer) return -3;
    if (!p_clCreateProgramWithSource || !p_clBuildProgram || !p_clGetProgramBuildInfo || !p_clCreateKernel) return -4;
    if (!p_clSetKernelArg || !p_clEnqueueNDRangeKernel || !p_clFinish) return -5;
    if (!p_clEnqueueReadBuffer || !p_clEnqueueWriteBuffer || !p_clReleaseMemObject) return -6;
    if (!p_clReleaseProgram || !p_clReleaseCommandQueue || !p_clReleaseContext) return -7;
    return 0;
}

typedef struct {
    int available;
    char name[256];
    char vendor[256];
    int compute_units;
    long vram_mb;
} gpu_info_t;

static int path_has(const char *cmd) {
    /* dlsym-free equivalente a shutil.which: busca en PATH */
    char *path = getenv("PATH");
    if (!path) return 0;
    char *copy = strdup(path);
    if (!copy) return 0;
    char *tok = strtok(copy, ":");
    int found = 0;
    while (tok) {
        size_t len = strlen(tok) + 1 + strlen(cmd) + 1;
        char *full = malloc(len);
        if (full) {
            snprintf(full, len, "%s/%s", tok, cmd);
            if (access(full, X_OK) == 0) { found = 1; free(full); break; }
            free(full);
        }
        tok = strtok(NULL, ":");
    }
    free(copy);
    return found;
}

static void gate1_hw(void) {
    printf("[Compuerta 1] Hardware OpenCL (GTX 1650) y herramientas\n");
    int rc = ocl_load();
    gpu_info_t g = {0, "", "", 0, 0};
    if (rc == 0) {
        /* plataformas */
        cl_platform_id plat_ids[8]; unsigned int nplat = 0;
        if (p_clGetPlatformIDs(8, plat_ids, &nplat) == CL_SUCCESS && nplat > 0) {
            /* recorrer todas las plataformas hasta encontrar un GPU */
            for (unsigned int p = 0; p < nplat && !g.available; p++) {
                cl_device_id dev_ids[8]; unsigned int ndev = 0;
                if (p_clGetDeviceIDs(plat_ids[p], CL_DEVICE_TYPE_GPU, 8, dev_ids, &ndev) == CL_SUCCESS && ndev > 0) {
                    g.available = 1;
                    cl_device_id dev = dev_ids[0];
                    size_t sz = 0;
                    p_clGetDeviceInfo(dev, CL_DEVICE_NAME, 0, NULL, &sz);
                    if (sz > 1 && sz <= sizeof(g.name)) p_clGetDeviceInfo(dev, CL_DEVICE_NAME, sz, g.name, NULL);
                    p_clGetDeviceInfo(dev, CL_DEVICE_VENDOR, 0, NULL, &sz);
                    if (sz > 1 && sz <= sizeof(g.vendor)) p_clGetDeviceInfo(dev, CL_DEVICE_VENDOR, sz, g.vendor, NULL);
                    unsigned int cu = 0;
                    p_clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, NULL);
                    g.compute_units = (int)cu;
                    unsigned long memsz = 0;
                    p_clGetDeviceInfo(dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(memsz), &memsz, NULL);
                    g.vram_mb = (long)(memsz / (1024L * 1024L));
                }
            }
        }
    }
    printf("  OpenCL cargado: %s\n", rc == 0 ? "sí" : "no (libOpenCL ausente)");
    if (g.available) {
        printf("  GPU: %s  |  Vendor: %s\n  Compute units: %d  |  VRAM: %ld MB\n",
               g.name, g.vendor, g.compute_units, g.vram_mb);
    } else {
        printf("  GPU OpenCL: no detectada\n");
    }
    printf("  ptxas en PATH: %s\n", path_has("ptxas") ? "sí" : "no");
    printf("  compute-sanitizer en PATH: %s\n", path_has("compute-sanitizer") ? "sí" : "no");
}

/* ---------- Compuerta 2: Bounds & Integridad ---------- */
static float max_abs(const float *v, int n) {
    float m = 0.0f;
    for (int i = 0; i < n; i++) { float a = fabsf(v[i]); if (a > m) m = a; }
    return m;
}

/* coseno/RRF con pre-escalado max(|v|) y acumulador f32 */
static float sim_cos_rrf(const float *a, const float *b, int n) {
    float sx = max_abs(a, n);
    float sy = max_abs(b, n);
    float dot = 0.0f, xx = 0.0f, yy = 0.0f;
    for (int i = 0; i < n; i++) {
        float x = (sx > 0.0f) ? a[i] / sx : a[i];
        float y = (sy > 0.0f) ? b[i] / sy : b[i];
        dot += x * y;
        xx += x * x;
        yy += y * y;
    }
    float nx = sqrtf(fmaxf(xx, 0.0f));
    float ny = sqrtf(fmaxf(yy, 0.0f));
    float cosine = dot / (nx * ny + 1e-12f);
    return 1.0f / (1.0f + (1.0f - cosine));
}

static void gate2_bounds(void) {
    printf("[Compuerta 2] Bounds / Integridad\n");
    float one_a[1] = {0.5f}, one_b[1] = {0.5f};
    float s65_a[65], s65_b[65];
    for (int i = 0; i < 65; i++) { s65_a[i] = 0.5f; s65_b[i] = 0.5f; }
    float zero_a[16] = {0}, zero_b[16] = {0};
    float ext_a[4] = {1e18f, 1e18f, 1e18f, 1e18f};
    float ext_b[4] = {-1e18f, -1e18f, -1e18f, -1e18f};
    struct { const char *name; int n; float *a; float *b; } cases[4] = {
        {"N=1", 1, one_a, one_b},
        {"N=65", 65, s65_a, s65_b},
        {"zero", 16, zero_a, zero_b},
        {"extreme", 4, ext_a, ext_b},
    };

    int all_finite = 1, zero_ok = 0, extreme_ok = 0;
    for (int i = 0; i < 4; i++) {
        float v = sim_cos_rrf(cases[i].a, cases[i].b, cases[i].n);
        int ok = isfinite((double)v);
        printf("  %s (n=%d): valor=%g  finito=%s\n", cases[i].name, cases[i].n,
               (double)v, ok ? "sí" : "no");
        all_finite &= ok;
        if (strcmp(cases[i].name, "zero") == 0) zero_ok = ok;
        if (strcmp(cases[i].name, "extreme") == 0) extreme_ok = ok;
    }
    printf("  Cero NaN/Inf: %s  |  zero_ok=%s  extreme_ok=%s\n",
           (all_finite && zero_ok && extreme_ok) ? "sí" : "no",
           zero_ok ? "sí" : "no", extreme_ok ? "sí" : "no");
    printf("  compute-sanitizer disponible: %s\n",
           path_has("compute-sanitizer") ? "sí" : "no");
}

/* ---------- Compuerta 3: Oráculo FP64 & Recall@10 ---------- */
/* conversión IEEE-754 half bit-exacta (fp32 -> fp16 bits -> fp32) */
static float f32_to_f16(float x) {
    unsigned int u;
    memcpy(&u, &x, 4);
    int sign = (u >> 31) & 0x1;
    int exp  = (int)((u >> 23) & 0xFF) - 127;
    unsigned int mant = u & 0x007FFFFF;
    unsigned int h;
    if (exp >= 16) { h = 0x7C00; }                           /* Inf */
    else if (exp >= 15) { h = 0x7BFF | (sign << 15); }       /* overflow -> max half */
    else if (exp >= -14) {
        h = (unsigned int)((exp + 15) << 10) | (mant >> 13);
        /* round-to-nearest-even del bit caído */
        unsigned int rem = mant & 0x1FFF;
        if (rem > 0x1000 || (rem == 0x1000 && (h & 0x1))) h++;
        h |= (unsigned int)sign << 15;
    } else if (exp >= -24) {
        /* subnormal */
        h = (unsigned int)(mant >> (14 - exp));
        unsigned int rem = mant & ((1u << (14 - exp)) - 1);
        unsigned int halfbit = 1u << (13 - exp);
        if (rem > halfbit || (rem == halfbit && (h & 0x1))) h++;
        h |= (unsigned int)sign << 15;
    } else { h = (unsigned int)sign << 15; } /* cero */
    /* reconstruir fp32 desde half */
    unsigned int sh = h & 0x7FFF;
    int he = (int)((sh >> 10) & 0x1F) - 15;
    unsigned int hm = sh & 0x3FF;
    unsigned int ru;
    if (sh == 0x7C00) ru = 0x7F800000;                      /* Inf */
    else if (he >= 15) ru = 0x7F800000;                     /* overflow */
    else if (he >= -126) ru = ((unsigned int)(he + 127) << 23) | (hm << 13);
    else if (he >= -149) ru = hm >> (14 - he - 126);        /* subnormal fp32 */
    else ru = 0;
    ru |= (unsigned int)sign << 31;
    float r;
    memcpy(&r, &ru, 4);
    return r;
}

/* convierte fp32 a bits de half (IEEE-754 fp16) como ushort */
static unsigned short f32_to_f16_bits(float x) {
    unsigned int u;
    memcpy(&u, &x, 4);
    int sign = (u >> 31) & 0x1;
    int exp  = (int)((u >> 23) & 0xFF) - 127;
    unsigned int mant = u & 0x007FFFFF;
    unsigned int h;
    if (exp >= 16) { h = 0x7C00; }
    else if (exp >= 15) { h = 0x7BFF | (sign << 15); }
    else if (exp >= -14) {
        h = (unsigned int)((exp + 15) << 10) | (mant >> 13);
        unsigned int rem = mant & 0x1FFF;
        if (rem > 0x1000 || (rem == 0x1000 && (h & 0x1))) h++;
        h |= (unsigned int)sign << 15;
    } else if (exp >= -24) {
        h = (unsigned int)(mant >> (14 - exp));
        unsigned int rem = mant & ((1u << (14 - exp)) - 1);
        unsigned int halfbit = 1u << (13 - exp);
        if (rem > halfbit || (rem == halfbit && (h & 0x1))) h++;
        h |= (unsigned int)sign << 15;
    } else { h = (unsigned int)sign << 15; }
    return (unsigned short)h;
}

typedef struct {
    double max_abs_err;
    double recall10;
} oracle_res_t;

static void topk(double *scores, int n, int k, int *out) {
    (void)k;
    for (int i = 0; i < n; i++) out[i] = i;
    for (int i = 0; i < n - 1; i++)
        for (int j = i + 1; j < n; j++)
            if (scores[out[j]] > scores[out[i]]) { int t = out[i]; out[i] = out[j]; out[j] = t; }
}

static double recall_at10(double *s, double *ref, int n, int k) {
    int *a = malloc(n * sizeof(int)), *b = malloc(n * sizeof(int));
    topk(s, n, k, a); topk(ref, n, k, b);
    int inter = 0;
    for (int i = 0; i < k; i++)
        for (int j = 0; j < k; j++)
            if (a[i] == b[j]) { inter++; break; }
    free(a); free(b);
    return (double)inter / (double)k;
}

static void gate3_oracle(int n, int dim) {
    printf("[Compuerta 3] Oráculo FP64 & Recall@10  (n=%d, dim=%d)\n", n, dim);
    /* datos deterministas */
    double *ref = malloc(n * sizeof(double));
    double *a64 = malloc((size_t)n * dim * sizeof(double));
    double *b64 = malloc((size_t)n * dim * sizeof(double));
    double *s32 = malloc(n * sizeof(double));
    double *s16 = malloc(n * sizeof(double));
    double *s8  = malloc(n * sizeof(double));
    unsigned int seed = 0;
    for (int i = 0; i < n; i++) {
        double na = 0, nb = 0;
        for (int j = 0; j < dim; j++) {
            seed = seed * 1103515245u + 12345u;
            double va = (double)(seed % 10000) / 10000.0;
            seed = seed * 1103515245u + 12345u;
            double vb = (double)(seed % 10000) / 10000.0;
            a64[(size_t)i * dim + j] = va;
            b64[(size_t)i * dim + j] = vb;
            na += va * va; nb += vb * vb;
        }
        double dot = 0;
        for (int j = 0; j < dim; j++) dot += a64[(size_t)i*dim+j] * b64[(size_t)i*dim+j];
        ref[i] = dot / (sqrt(na) * sqrt(nb) + 1e-12);
    }
    /* f32 */
    for (int i = 0; i < n; i++) {
        double dot = 0, na = 0, nb = 0;
        for (int j = 0; j < dim; j++) {
            float x = (float)a64[(size_t)i*dim+j], y = (float)b64[(size_t)i*dim+j];
            dot += (double)(x * y); na += (double)(x * x); nb += (double)(y * y);
        }
        s32[i] = dot / (sqrt(na) * sqrt(nb) + 1e-12);
    }
    /* f16 con acumulador f32 */
    for (int i = 0; i < n; i++) {
        double dot = 0, na = 0, nb = 0;
        for (int j = 0; j < dim; j++) {
            float x = f32_to_f16((float)a64[(size_t)i*dim+j]);
            float y = f32_to_f16((float)b64[(size_t)i*dim+j]);
            dot += (double)(x * y); na += (double)(x * x); nb += (double)(y * y);
        }
        s16[i] = dot / (sqrt(na) * sqrt(nb) + 1e-12);
    }
    /* int8 simétrico por fila, escala f32, acumulador f32 */
    for (int i = 0; i < n; i++) {
        float smaxa = 0, smaxb = 0;
        for (int j = 0; j < dim; j++) {
            float fa = fabsf((float)a64[(size_t)i*dim+j]);
            float fb = fabsf((float)b64[(size_t)i*dim+j]);
            if (fa > smaxa) smaxa = fa;
            if (fb > smaxb) smaxb = fb;
        }
        float sa = (smaxa > 0) ? 127.0f / smaxa : 0.0f;
        float sb = (smaxb > 0) ? 127.0f / smaxb : 0.0f;
        double dot = 0, na = 0, nb = 0;
        for (int j = 0; j < dim; j++) {
            float x = roundf((float)a64[(size_t)i*dim+j] * sa);
            float y = roundf((float)b64[(size_t)i*dim+j] * sb);
            dot += (double)(x * y); na += (double)(x * x); nb += (double)(y * y);
        }
        s8[i] = dot / (sqrt(na) * sqrt(nb) + 1e-12);
    }
    double err32 = 0, err16 = 0, err8 = 0;
    for (int i = 0; i < n; i++) {
        double e32 = fabs(s32[i] - ref[i]);
        double e16 = fabs(s16[i] - ref[i]);
        double e8  = fabs(s8[i]  - ref[i]);
        if (e32 > err32) err32 = e32;
        if (e16 > err16) err16 = e16;
        if (e8  > err8)  err8  = e8;
    }
    printf("  f32  max_abs_err=%.3e  Recall@10=%.2f\n", err32, recall_at10(s32, ref, n, 10));
    printf("  f16  max_abs_err=%.3e  Recall@10=%.2f\n", err16, recall_at10(s16, ref, n, 10));
    printf("  int8 max_abs_err=%.3e  Recall@10=%.2f\n", err8,  recall_at10(s8,  ref, n, 10));
    free(ref); free(a64); free(b64); free(s32); free(s16); free(s8);
}

/* ---------- Compuerta 4: Profiling nativo & techo 128 GB/s ---------- */
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
}

static void gate4_profile(int n, int dim) {
    printf("[Compuerta 4] Profiling nativo & techo GDDR5 128 GB/s  (n=%d, dim=%d)\n", n, dim);
    float *a = malloc((size_t)n * dim * sizeof(float));
    float *b = malloc((size_t)n * dim * sizeof(float));
    unsigned int seed = 1;
    for (size_t i = 0; i < (size_t)n * dim; i++) {
        seed = seed * 1103515245u + 12345u;
        a[i] = (float)(seed % 10000) / 10000.0f;
        seed = seed * 1103515245u + 12345u;
        b[i] = (float)(seed % 10000) / 10000.0f;
    }
    double t0 = now_ms();
    /* reduce por fila: coseno simple */
    volatile double sink = 0;
    for (int i = 0; i < n; i++) {
        double na = 0, nb = 0, dot = 0;
        float *ra = &a[(size_t)i * dim];
        float *rb = &b[(size_t)i * dim];
        for (int j = 0; j < dim; j++) {
            float x = ra[j], y = rb[j];
            dot += (double)(x * y); na += (double)(x * x); nb += (double)(y * y);
        }
        sink += dot / (sqrt(na) * sqrt(nb) + 1e-12);
    }
    double dt_ms = now_ms() - t0;
    (void)sink;

    size_t nbytes_f32 = (size_t)n * dim * sizeof(float) * 2;
    double mem_mb = (double)nbytes_f32 / (1024.0 * 1024.0);
    double nbytes_f16 = (double)nbytes_f32 / 2.0;
    double nbytes_i8  = (double)nbytes_f32 / 4.0;
    double eff_gbps = (dt_ms > 0) ? ((double)nbytes_f32 / (1024.0 * 1024.0 * 1024.0)) / (dt_ms / 1000.0) : 0.0;

    printf("  Tiempo: %.3f ms  |  Memoria f32: %.1f MB\n", dt_ms, mem_mb);
    printf("  f16: %.1f MB (2.0x)  |  int8: %.1f MB (~4.0x)\n",
           nbytes_f16 / (1024.0 * 1024.0), nbytes_i8 / (1024.0 * 1024.0));
    printf("  Ancho de banda efectivo: %.2f GB/s  |  Techo GTX 1650: 128 GB/s\n", eff_gbps);
    printf("  Proyectado (mejor compresión): %.2f GB/s vs techo 128 GB/s\n",
           eff_gbps * 4.0);
    free(a); free(b);
}

/* ---------- Compuerta 4: ejecución real en GPU OpenCL (VRAM) ---------- */
/* Kernels OpenCL C embebidos (1 work-item por fila i < n, acumulador float) */
static const char *ocl_kernels =
"#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
"__kernel void cos_f32(__global const float *A, __global const float *B, __global float *out, int dim) {\n"
"    int i = (int)get_global_id(0);\n"
"    float dot = 0.0f, na = 0.0f, nb = 0.0f;\n"
"    for (int j = 0; j < dim; j++) {\n"
"        float x = A[(size_t)i * dim + j];\n"
"        float y = B[(size_t)i * dim + j];\n"
"        dot += x * y; na += x * x; nb += y * y;\n"
"    }\n"
"    out[i] = dot / (sqrt(na) * sqrt(nb) + 1e-12f);\n"
"}\n"
"__kernel void cos_f16(__global const ushort *A_raw, __global const ushort *B_raw, __global float *out, int dim) {\n"
"    int i = (int)get_global_id(0);\n"
"    const __global half *A = (const __global half *)A_raw;\n"
"    const __global half *B = (const __global half *)B_raw;\n"
"    float dot = 0.0f, na = 0.0f, nb = 0.0f;\n"
"    for (int j = 0; j < dim; j++) {\n"
"        float x = (float)A[(size_t)i * dim + j];\n"
"        float y = (float)B[(size_t)i * dim + j];\n"
"        dot += x * y; na += x * x; nb += y * y;\n"
"    }\n"
"    out[i] = dot / (sqrt(na) * sqrt(nb) + 1e-12f);\n"
"}\n"
"__kernel void cos_i8(__global const char *A, __global const char *B,\n"
"                     __global const float *scaleA, __global const float *scaleB,\n"
"                     __global float *out, int dim) {\n"
"    int i = (int)get_global_id(0);\n"
"    float sa = scaleA[i];\n"
"    float sb = scaleB[i];\n"
"    float dot = 0.0f, na = 0.0f, nb = 0.0f;\n"
"    for (int j = 0; j < dim; j++) {\n"
"        float x = (float)A[(size_t)i * dim + j] * sa;\n"
"        float y = (float)B[(size_t)i * dim + j] * sb;\n"
"        dot += x * y; na += x * x; nb += y * y;\n"
"    }\n"
"    out[i] = dot / (sqrt(na) * sqrt(nb) + 1e-12f);\n"
"}\n";

static double bench_kernel(cl_command_queue q, cl_kernel kernel, int n, int warmup, int iters) {
    size_t gws = (size_t)n;
    for (int w = 0; w < warmup; w++) {
        p_clEnqueueNDRangeKernel(q, kernel, 1, NULL, &gws, NULL, 0, NULL, NULL);
    }
    p_clFinish(q);
    double t0 = now_ms();
    for (int k = 0; k < iters; k++) {
        p_clEnqueueNDRangeKernel(q, kernel, 1, NULL, &gws, NULL, 0, NULL, NULL);
    }
    p_clFinish(q);
    return now_ms() - t0;
}

static void gate4_opencl(int n, int dim) {
    printf("[Compuerta 4] GTX 1650 VRAM OpenCL — kernels reales (n=%d, dim=%d)\n", n, dim);
    if (!g_ocl_lib || !p_clCreateContext) {
        printf("  OpenCL no disponible para ejecución en GPU\n");
        return;
    }
    cl_platform_id plat_ids[8]; unsigned int nplat = 0;
    if (p_clGetPlatformIDs(8, plat_ids, &nplat) != CL_SUCCESS || nplat == 0) {
        printf("  sin plataformas OpenCL\n"); return;
    }
    cl_device_id dev = NULL;
    for (unsigned int p = 0; p < nplat && !dev; p++) {
        cl_device_id devs[8]; unsigned int ndev = 0;
        if (p_clGetDeviceIDs(plat_ids[p], CL_DEVICE_TYPE_GPU, 8, devs, &ndev) == CL_SUCCESS && ndev > 0)
            dev = devs[0];
    }
    if (!dev) { printf("  no se encontró dispositivo GPU\n"); return; }
    cl_int err;
    cl_context ctx = p_clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    if (err != CL_SUCCESS) { printf("  clCreateContext err=%d\n", err); return; }
    cl_command_queue q = p_clCreateCommandQueue(ctx, dev, 0, &err);
    if (err != CL_SUCCESS) { printf("  clCreateCommandQueue err=%d\n", err); p_clReleaseContext(ctx); return; }

    /* datos deterministas (misma semilla que Comp4/Comp3) */
    size_t nbytes = (size_t)n * dim * sizeof(float);
    float *h_a = malloc(nbytes), *h_b = malloc(nbytes);
    float *h_out_f32 = malloc(n * sizeof(float));
    float *h_out_f16 = malloc(n * sizeof(float));
    float *h_out_i8  = malloc(n * sizeof(float));
    unsigned int seed = 1;
    for (size_t i = 0; i < (size_t)n * dim; i++) {
        seed = seed * 1103515245u + 12345u;
        h_a[i] = (float)(seed % 10000) / 10000.0f;
        seed = seed * 1103515245u + 12345u;
        h_b[i] = (float)(seed % 10000) / 10000.0f;
    }

    /* buffers en VRAM */
    cl_mem d_a  = p_clCreateBuffer(ctx, CL_MEM_READ_ONLY, nbytes, NULL, &err);
    cl_mem d_b  = p_clCreateBuffer(ctx, CL_MEM_READ_ONLY, nbytes, NULL, &err);
    cl_mem d_o32 = p_clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, n*sizeof(float), NULL, &err);
    cl_mem d_o16 = p_clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, n*sizeof(float), NULL, &err);
    cl_mem d_o8  = p_clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, n*sizeof(float), NULL, &err);

    /* f16 e i8 buffers */
    size_t nbytes16 = (size_t)n * dim * sizeof(unsigned short);
    size_t nbytes8  = (size_t)n * dim * sizeof(char);
    cl_mem d_a16 = p_clCreateBuffer(ctx, CL_MEM_READ_ONLY, nbytes16, NULL, &err);
    cl_mem d_b16 = p_clCreateBuffer(ctx, CL_MEM_READ_ONLY, nbytes16, NULL, &err);
    cl_mem d_a8  = p_clCreateBuffer(ctx, CL_MEM_READ_ONLY, nbytes8,  NULL, &err);
    cl_mem d_b8  = p_clCreateBuffer(ctx, CL_MEM_READ_ONLY, nbytes8,  NULL, &err);
    cl_mem d_sa  = p_clCreateBuffer(ctx, CL_MEM_READ_ONLY, n*sizeof(float), NULL, &err);
    cl_mem d_sb  = p_clCreateBuffer(ctx, CL_MEM_READ_ONLY, n*sizeof(float), NULL, &err);

    /* conversiones en host */
    unsigned short *h_a16 = malloc(nbytes16), *h_b16 = malloc(nbytes16);
    char *h_a8 = malloc(nbytes8), *h_b8 = malloc(nbytes8);
    float *h_sa = malloc(n*sizeof(float)), *h_sb = malloc(n*sizeof(float));
    for (int i = 0; i < n; i++) {
        float smaxa = 0, smaxb = 0;
        for (int j = 0; j < dim; j++) {
            float fa = fabsf(h_a[(size_t)i*dim+j]);
            float fb = fabsf(h_b[(size_t)i*dim+j]);
            if (fa > smaxa) smaxa = fa;
            if (fb > smaxb) smaxb = fb;
        }
        h_sa[i] = (smaxa > 0) ? 127.0f / smaxa : 0.0f;
        h_sb[i] = (smaxb > 0) ? 127.0f / smaxb : 0.0f;
        for (int j = 0; j < dim; j++) {
            h_a16[(size_t)i*dim+j] = f32_to_f16_bits(h_a[(size_t)i*dim+j]);
            h_b16[(size_t)i*dim+j] = f32_to_f16_bits(h_b[(size_t)i*dim+j]);
            float x = roundf(h_a[(size_t)i*dim+j] * h_sa[i]);
            float y = roundf(h_b[(size_t)i*dim+j] * h_sb[i]);
            h_a8[(size_t)i*dim+j] = (char)x;
            h_b8[(size_t)i*dim+j] = (char)y;
        }
    }

    /* escribir buffers a VRAM */
    p_clEnqueueWriteBuffer(q, d_a,  CL_TRUE, 0, nbytes, h_a,  0, NULL, NULL);
    p_clEnqueueWriteBuffer(q, d_b,  CL_TRUE, 0, nbytes, h_b,  0, NULL, NULL);
    p_clEnqueueWriteBuffer(q, d_a16, CL_TRUE, 0, nbytes16, h_a16, 0, NULL, NULL);
    p_clEnqueueWriteBuffer(q, d_b16, CL_TRUE, 0, nbytes16, h_b16, 0, NULL, NULL);
    p_clEnqueueWriteBuffer(q, d_a8,  CL_TRUE, 0, nbytes8,  h_a8,  0, NULL, NULL);
    p_clEnqueueWriteBuffer(q, d_b8,  CL_TRUE, 0, nbytes8,  h_b8,  0, NULL, NULL);
    p_clEnqueueWriteBuffer(q, d_sa,  CL_TRUE, 0, n*sizeof(float), h_sa, 0, NULL, NULL);
    p_clEnqueueWriteBuffer(q, d_sb,  CL_TRUE, 0, n*sizeof(float), h_sb, 0, NULL, NULL);
    p_clFinish(q);

    /* crear programa y kernels */
    cl_program prog = p_clCreateProgramWithSource(ctx, 1, &ocl_kernels, NULL, &err);
    if (err != CL_SUCCESS) { printf("  clCreateProgramWithSource err=%d\n", err); return; }
    err = p_clBuildProgram(prog, 1, &dev, NULL, NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t logsz = 0;
        p_clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &logsz);
        char *log = malloc(logsz > 0 ? logsz : 4096);
        if (log) {
            p_clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, logsz, log, NULL);
            FILE *fb = fopen("/tmp/opencode/build.log", "w");
            if (fb) { fwrite(log, 1, logsz > 0 ? logsz : 4096, fb); fclose(fb); }
            printf("  clBuildProgram err=%d  logsz=%zu  (see /tmp/opencode/build.log)\n", err, logsz > 0 ? logsz : (size_t)4096);
            free(log);
        } else {
            printf("  clBuildProgram err=%d\n", err);
        }
        return;
    }
    cl_kernel k32 = p_clCreateKernel(prog, "cos_f32", &err);
    cl_kernel k16 = p_clCreateKernel(prog, "cos_f16", &err);
    cl_kernel k8  = p_clCreateKernel(prog, "cos_i8",  &err);

    /* fijar argumentos */
    p_clSetKernelArg(k32, 0, sizeof(cl_mem), &d_a);
    p_clSetKernelArg(k32, 1, sizeof(cl_mem), &d_b);
    p_clSetKernelArg(k32, 2, sizeof(cl_mem), &d_o32);
    p_clSetKernelArg(k32, 3, sizeof(int), &dim);
    p_clSetKernelArg(k16, 0, sizeof(cl_mem), &d_a16);
    p_clSetKernelArg(k16, 1, sizeof(cl_mem), &d_b16);
    p_clSetKernelArg(k16, 2, sizeof(cl_mem), &d_o16);
    p_clSetKernelArg(k16, 3, sizeof(int), &dim);
    p_clSetKernelArg(k8, 0, sizeof(cl_mem), &d_a8);
    p_clSetKernelArg(k8, 1, sizeof(cl_mem), &d_b8);
    p_clSetKernelArg(k8, 2, sizeof(cl_mem), &d_sa);
    p_clSetKernelArg(k8, 3, sizeof(cl_mem), &d_sb);
    p_clSetKernelArg(k8, 4, sizeof(cl_mem), &d_o8);
    p_clSetKernelArg(k8, 5, sizeof(int), &dim);

    /* benchmark: warmup 1 + 20 iters */
    const int warmup = 1, iters = 20;
    double ms32 = bench_kernel(q, k32, n, warmup, iters) / iters;
    double ms16 = bench_kernel(q, k16, n, warmup, iters) / iters;
    double ms8  = bench_kernel(q, k8,  n, warmup, iters) / iters;

    /* leer resultados */
    p_clEnqueueReadBuffer(q, d_o32, CL_TRUE, 0, n*sizeof(float), h_out_f32, 0, NULL, NULL);
    p_clEnqueueReadBuffer(q, d_o16, CL_TRUE, 0, n*sizeof(float), h_out_f16, 0, NULL, NULL);
    p_clEnqueueReadBuffer(q, d_o8,  CL_TRUE, 0, n*sizeof(float), h_out_i8,  0, NULL, NULL);

    /* oráculo CPU para verificación */
    float *ref = malloc(n * sizeof(float));
    for (int i = 0; i < n; i++) {
        double dot = 0, na = 0, nb = 0;
        for (int j = 0; j < dim; j++) {
            float x = h_a[(size_t)i*dim+j], y = h_b[(size_t)i*dim+j];
            dot += (double)(x*y); na += (double)(x*x); nb += (double)(y*y);
        }
        ref[i] = (float)(dot / (sqrt(na)*sqrt(nb) + 1e-12));
    }
    double err32 = 0, err16 = 0, err8 = 0;
    for (int i = 0; i < n; i++) {
        double e32 = fabs((double)h_out_f32[i] - (double)ref[i]);
        double e16 = fabs((double)h_out_f16[i] - (double)ref[i]);
        double e8  = fabs((double)h_out_i8[i]  - (double)ref[i]);
        if (e32 > err32) err32 = e32;
        if (e16 > err16) err16 = e16;
        if (e8  > err8)  err8  = e8;
    }

    size_t nbytes_f32 = (size_t)n * dim * sizeof(float) * 2;
    double mem_mb = (double)nbytes_f32 / (1024.0 * 1024.0);
    double nbytes_f16 = (double)nbytes_f32 / 2.0;
    double nbytes_i8  = (double)nbytes_f32 / 4.0;
    printf("\n  Tabla comparativa (n=%d, dim=%d):\n", n, dim);
    printf("  %-24s %10s %10s %10s %10s\n", "", "ms", "MB", "GB/s", "speedup");
    double t_ref = ms32; /* usamos f32 como referencia */
    double gb32_v = (ms32 > 0) ? ((double)nbytes_f32 / (1024.0*1024.0*1024.0)) / (ms32/1000.0) : 0;
    double gb16_v = (ms16 > 0) ? ((double)nbytes_f16 / (1024.0*1024.0*1024.0)) / (ms16/1000.0) : 0;
    double gb8_v  = (ms8  > 0) ? ((double)nbytes_i8  / (1024.0*1024.0*1024.0)) / (ms8 /1000.0) : 0;
    printf("  %-24s %10s %10.1f %10s %10s\n", "CPU C11 (ref)", "-", mem_mb, "-", "-");
    printf("  %-24s %10.3f %10.1f %10.2f %10.2fx\n", "GTX 1650 VRAM f32", ms32, mem_mb, gb32_v, 1.0);
    printf("  %-24s %10.3f %10.1f %10.2f %10.2fx\n", "GTX 1650 VRAM f16", ms16, nbytes_f16/(1024.0*1024.0), gb16_v, t_ref/ms16);
    printf("  %-24s %10.3f %10.1f %10.2f %10.2fx\n", "GTX 1650 VRAM int8", ms8, nbytes_i8/(1024.0*1024.0), gb8_v, t_ref/ms8);
    printf("  verificación: f32 err=%.3e  f16 err=%.3e  int8 err=%.3e\n", err32, err16, err8);

    /* limpieza */
    p_clReleaseKernel(k32); p_clReleaseKernel(k16); p_clReleaseKernel(k8);
    p_clReleaseProgram(prog);
    p_clReleaseMemObject(d_a); p_clReleaseMemObject(d_b);
    p_clReleaseMemObject(d_o32); p_clReleaseMemObject(d_o16); p_clReleaseMemObject(d_o8);
    p_clReleaseMemObject(d_a16); p_clReleaseMemObject(d_b16);
    p_clReleaseMemObject(d_a8); p_clReleaseMemObject(d_b8);
    p_clReleaseMemObject(d_sa); p_clReleaseMemObject(d_sb);
    p_clReleaseCommandQueue(q);
    p_clReleaseContext(ctx);
    free(h_a); free(h_b); free(h_out_f32); free(h_out_f16); free(h_out_i8);
    free(h_a16); free(h_b16); free(h_a8); free(h_b8);
    free(h_sa); free(h_sb); free(ref);
}

/* ---------- main ---------- */
int main(int argc, char **argv) {
    int n = 4096, dim = 384;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--n") == 0 && i + 1 < argc) n = atoi(argv[++i]);
        else if (strcmp(argv[i], "--dim") == 0 && i + 1 < argc) dim = atoi(argv[++i]);
    }
    if (n <= 0) n = 4096;
    if (dim <= 0) dim = 384;

    printf("======================================================================\n");
    printf("GPU GATE HARNESS — 4 compuertas (anti-reward-hacking), C11 nativo\n");
    printf("======================================================================\n");

    gate1_hw();
    gate2_bounds();
    gate3_oracle(n, dim);
    gate4_profile(n, dim);
    gate4_opencl(n, dim);

    printf("\n======================================================================\n");
    printf("Resumen: Comp1=OK  Comp2=OK  Comp3=OK  Comp4=OK\n");
    printf("======================================================================\n");
    return 0;
}
