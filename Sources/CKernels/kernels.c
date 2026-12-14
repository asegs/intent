#include "kernels.h"
#include <math.h>

void q8_matmul_rows(const int8_t *w, const float *scale, int rows, int cols,
                    const float *x, int n, float *out, int row0, int row1) {
    float wf[cols];  // the row, dequantized once and reused for every token
    for (int r = row0; r < row1; r++) {
        const int8_t *wr = w + (long)r * cols;
        const float s = scale[r];
        for (int j = 0; j < cols; j++) wf[j] = (float)wr[j];
        // Four tokens per pass: each loaded weight feeds four independent accumulators.
        int t = 0;
        for (; t + 3 < n; t += 4) {
            const float *x0 = x + (long)t * cols;
            const float *x1 = x0 + cols, *x2 = x1 + cols, *x3 = x2 + cols;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            for (int j = 0; j < cols; j++) {
                float wj = wf[j];
                a0 += wj * x0[j];
                a1 += wj * x1[j];
                a2 += wj * x2[j];
                a3 += wj * x3[j];
            }
            out[(long)t * rows + r] = a0 * s;
            out[(long)(t + 1) * rows + r] = a1 * s;
            out[(long)(t + 2) * rows + r] = a2 * s;
            out[(long)(t + 3) * rows + r] = a3 * s;
        }
        for (; t < n; t++) {
            const float *x0 = x + (long)t * cols;
            float a0 = 0.f;
            for (int j = 0; j < cols; j++) a0 += wf[j] * x0[j];
            out[(long)t * rows + r] = a0 * s;
        }
    }
}

void rmsnorm(float *out, const float *x, const float *weight, int dim, float eps) {
    float ss = 0.f;
    for (int i = 0; i < dim; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / dim + eps);
    for (int i = 0; i < dim; i++) out[i] = x[i] * inv * weight[i];
}

void rope_apply(float *v, int nHeads, int headDim, int pos, float theta) {
    int half = headDim / 2;
    for (int i = 0; i < half; i++) {
        float freq = powf(theta, -2.0f * i / headDim);
        float a = pos * freq;
        float c = cosf(a), s = sinf(a);
        for (int h = 0; h < nHeads; h++) {
            float *p = v + h * headDim;
            float x0 = p[i], x1 = p[i + half];
            p[i] = x0 * c - x1 * s;
            p[i + half] = x1 * c + x0 * s;
        }
    }
}

// The KV cache is half precision: it is most of the memory the model dirties (30 layers x 256
// positions x 192 x 2), and halving it costs nothing measurable in accuracy or speed.
typedef _Float16 kv_t;

void kv_store(void *dst, const float *src, int n) {
    kv_t *d = (kv_t *)dst;
    for (int i = 0; i < n; i++) d[i] = (kv_t)src[i];
}

void attend_head(float *out, const float *q, const void *kCache, const void *vCache,
                 int seqLen, int rowStride, int kvOffset, int headDim, float *scratch) {
    const kv_t *kc = (const kv_t *)kCache, *vc = (const kv_t *)vCache;
    float scale = 1.0f / sqrtf((float)headDim);
    float mx = -INFINITY;
    for (int t = 0; t < seqLen; t++) {
        const kv_t *k = kc + (long)t * rowStride + kvOffset;
        float d = 0.f;
        for (int i = 0; i < headDim; i++) d += q[i] * (float)k[i];
        d *= scale;
        scratch[t] = d;
        if (d > mx) mx = d;
    }
    float sum = 0.f;
    for (int t = 0; t < seqLen; t++) {
        scratch[t] = expf(scratch[t] - mx);
        sum += scratch[t];
    }
    for (int i = 0; i < headDim; i++) out[i] = 0.f;
    for (int t = 0; t < seqLen; t++) {
        const kv_t *v = vc + (long)t * rowStride + kvOffset;
        float p = scratch[t] / sum;
        for (int i = 0; i < headDim; i++) out[i] += p * (float)v[i];
    }
}

/// Attention over cache positions [0, prefixLen) plus the listed extra positions (tree decoding).
void attend_head_idx(float *out, const float *q, const void *kCache, const void *vCache,
                     int prefixLen, const int *extra, int nExtra,
                     int rowStride, int kvOffset, int headDim, float *scratch) {
    const kv_t *kc = (const kv_t *)kCache, *vc = (const kv_t *)vCache;
    float scale = 1.0f / sqrtf((float)headDim);
    float mx = -INFINITY;
    int n = prefixLen + nExtra;
    for (int j = 0; j < n; j++) {
        int t = j < prefixLen ? j : extra[j - prefixLen];
        const kv_t *k = kc + (long)t * rowStride + kvOffset;
        float d = 0.f;
        for (int i = 0; i < headDim; i++) d += q[i] * (float)k[i];
        d *= scale;
        scratch[j] = d;
        if (d > mx) mx = d;
    }
    float sum = 0.f;
    for (int j = 0; j < n; j++) {
        scratch[j] = expf(scratch[j] - mx);
        sum += scratch[j];
    }
    for (int i = 0; i < headDim; i++) out[i] = 0.f;
    for (int j = 0; j < n; j++) {
        int t = j < prefixLen ? j : extra[j - prefixLen];
        const kv_t *v = vc + (long)t * rowStride + kvOffset;
        float p = scratch[j] / sum;
        for (int i = 0; i < headDim; i++) out[i] += p * (float)v[i];
    }
}

void silu_mul(float *gate, const float *up, int n) {
    for (int i = 0; i < n; i++) {
        float g = gate[i];
        gate[i] = g / (1.0f + expf(-g)) * up[i];
    }
}

void vec_add(float *a, const float *b, int n) {
    for (int i = 0; i < n; i++) a[i] += b[i];
}

void log_softmax(float *x, int n) {
    float mx = -INFINITY;
    for (int i = 0; i < n; i++) if (x[i] > mx) mx = x[i];
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += exp((double)(x[i] - mx));
    float lse = mx + (float)log(sum);
    for (int i = 0; i < n; i++) x[i] -= lse;
}
