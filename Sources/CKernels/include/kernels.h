#ifndef SWIPE_KERNELS_H
#define SWIPE_KERNELS_H

#include <stdint.h>

/// out[t * rows + r] = scale[r] * dot(w[r, :], x[t, :]) for r in [row0, row1), t in [0, n).
/// w is int8 [rows x cols] row-major, x is float [n x cols].
void q8_matmul_rows(const int8_t *w, const float *scale, int rows, int cols,
                    const float *x, int n, float *out, int row0, int row1);

/// out = x / rms(x) * weight
void rmsnorm(float *out, const float *x, const float *weight, int dim, float eps);

/// Non-interleaved (rotate_half) RoPE applied in place to `nHeads` heads of `headDim`.
void rope_apply(float *v, int nHeads, int headDim, int pos, float theta);

/// Causal attention for a single query head against `seqLen` cached positions.
/// k/v cache rows have stride `rowStride` floats; the head's slice starts at `kvOffset`.
/// `scratch` must hold seqLen floats.
void attend_head(float *out, const float *q, const float *kCache, const float *vCache,
                 int seqLen, int rowStride, int kvOffset, int headDim, float *scratch);

/// gate[i] = silu(gate[i]) * up[i]
void attend_head_idx(float *out, const float *q, const float *kCache, const float *vCache,
                     int prefixLen, const int *extra, int nExtra,
                     int rowStride, int kvOffset, int headDim, float *scratch);
void silu_mul(float *gate, const float *up, int n);

/// a[i] += b[i]
void vec_add(float *a, const float *b, int n);

/// In-place log-softmax; returns nothing.
void log_softmax(float *x, int n);

#endif
