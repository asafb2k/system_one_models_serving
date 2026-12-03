// CUDA kernels of bison/engine.py, launched on the caller's current PyTorch stream, so each is ordered with
// the PyTorch operations around it. bison/kernels.py compiles this file and validates every tensor before a launch.
// Target: sm_89 (NVIDIA L40S / RTX 4090 Ada Lovelace), CUDA 12.8+.
//
// NaN: a row that holds a NaN (or an Inf) leaves every kernel as NaN, in all of its outputs. The per-row FP8
// kernels reduce |v| with nan_max, because fmaxf returns the other operand when one is NaN and would hide it
// behind a finite scale.
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

static __device__ __forceinline__ uint16_t bf16_u16(float f) {  // float32 -> bfloat16 bits, round to nearest even
    uint32_t x = __float_as_uint(f);
    if ((x & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((x >> 16) | 0x0040u);  // NaN stays NaN
    x += 0x7FFFu + ((x >> 16) & 1u);
    return (uint16_t)(x >> 16);
}

static __device__ __forceinline__ uint64_t bf16(float f) { return (uint64_t)bf16_u16(f); }

static __device__ __forceinline__ float f32(uint16_t v) { return __uint_as_float((uint32_t)v << 16); }

static __device__ __forceinline__ uint8_t fp8_e4m3(float f) {
    return (uint8_t)__nv_cvt_float_to_fp8(f, __NV_SATFINITE, __NV_E4M3);
}

static __device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ float nan_max(float a, float b) {  // max that keeps a NaN
    return (a != a) ? a : ((b != b) ? b : fmaxf(a, b));
}

static __device__ __forceinline__ float warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) v = nan_max(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

// The FP8 scale of a row from its largest magnitude: amax / 448, floored for an all-zero row, NaN for a NaN row.
static __device__ __forceinline__ float fp8_row_scale(float amax) {
    return (amax != amax) ? amax : fmaxf(amax, 1e-12f) * (1.0f / 448.0f);
}

static __device__ __forceinline__ float block_sum_256(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    v = (threadIdx.x < 8) ? smem[lane] : 0.f;
    if (wid == 0) {
        v = warp_sum(v);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    return smem[0];
}

static __device__ __forceinline__ float block_max_256(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = warp_max(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    v = (threadIdx.x < 8) ? smem[lane] : 0.f;
    if (wid == 0) {
        v = warp_max(v);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    return smem[0];
}

// ---------------------------------------------------------------------------
// 1. Expand packed weight codes into bfloat16 weights (bison/quant.py)
// ---------------------------------------------------------------------------
//   out[e] = bfloat16(levels[code[e]] * scales[scale[e / 64]])        computed in float32
__global__ void dequant_kernel(const uint8_t* __restrict__ packed, const uint8_t* __restrict__ scale,
                               const float* __restrict__ scales, const float* __restrict__ levels,
                               uint64_t* __restrict__ out, int bits, long long n_units) {
    long long u = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n_units) return;
    const uint8_t* p = packed + u * bits;
    uint64_t word = 0;
    for (int b = 0; b < bits; ++b) word |= (uint64_t)p[b] << (8 * b);
    const float s = scales[scale[u >> 3]];
    const uint64_t mask = (1ull << bits) - 1;
    uint64_t lo = 0, hi = 0;
    for (int j = 0; j < 4; ++j) {
        lo |= bf16(levels[(word >> (bits * j)) & mask] * s) << (16 * j);
        hi |= bf16(levels[(word >> (bits * (j + 4))) & mask] * s) << (16 * j);
    }
    out[2 * u] = lo;
    out[2 * u + 1] = hi;
}

// ---------------------------------------------------------------------------
// 2. Gemma's RMS norm over the last axis of bfloat16 rows (FP32 arithmetic)
// ---------------------------------------------------------------------------
__global__ void rmsnorm_kernel(const uint16_t* x, const uint16_t* __restrict__ w, uint16_t* y, int dim,
                               long long rows, float eps) {
    const long long row = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const uint16_t* xr = x + row * dim;
    float acc = 0.f;
    for (int j = lane; j < dim; j += 32) {
        const float v = f32(xr[j]);
        acc += v * v;
    }
    acc = warp_sum(acc);
    const float r = rsqrtf(acc / (float)dim + eps);
    uint16_t* yr = y + row * dim;
    for (int j = lane; j < dim; j += 32) {
        float v = f32(xr[j]) * r;
        if (w) v *= f32(w[j]);
        yr[j] = bf16_u16(v);
    }
}

// ---------------------------------------------------------------------------
// 3. Fused RMSNorm + dynamic per-row FP8 E4M3 quantization (one block per row)
// ---------------------------------------------------------------------------
// Reads BF16 x, computes y_j = (x_j * rsqrt(mean(x^2) + eps)) * w_j in FP32,
// computes scale = max(amax(|y|), 1e-12) / 448.0 (NaN if the row has one), writes FP8 E4M3(y / scale) and scale.
__global__ void rmsnorm_fp8_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                   uint8_t* __restrict__ out_fp8, float* __restrict__ scale_out,
                                   int dim, long long rows, float eps) {
    const long long row = (long long)blockIdx.x;
    if (row >= rows) return;
    __shared__ float smem[8];
    const uint16_t* xr = x + row * dim;
    float acc = 0.f;
    for (int j = threadIdx.x; j < dim; j += 256) {
        const float v = f32(xr[j]);
        acc += v * v;
    }
    const float total_sq = block_sum_256(acc, smem);
    const float r = rsqrtf(total_sq / (float)dim + eps);

    float amax = 0.f;
    for (int j = threadIdx.x; j < dim; j += 256) {
        float v = f32(xr[j]) * r;
        if (w) v *= f32(w[j]);
        amax = nan_max(amax, fabsf(v));
    }
    const float row_amax = block_max_256(amax, smem);
    const float scale = fp8_row_scale(row_amax);
    const float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0) scale_out[row] = scale;

    uint8_t* yr = out_fp8 + row * dim;
    for (int j = threadIdx.x; j < dim; j += 256) {
        float v = f32(xr[j]) * r;
        if (w) v *= f32(w[j]);
        yr[j] = fp8_e4m3(v * inv_scale);
    }
}

// ---------------------------------------------------------------------------
// 4. Fused Residual Update + Optional Layer Scalar + Optional Next RMSNorm (-> BF16 or FP8)
// ---------------------------------------------------------------------------
// Performs in one kernel launch (matching reference BF16 rounding steps):
//   1. yn = bf16(rmsnorm(y, post_w, eps))
//   2. h[row] = bf16(h[row] + yn)
//   3. if scalar_ptr: h[row] = bf16(h[row] * (*scalar_ptr))
//   4. if next_bf16 or next_fp8:
//        z = rmsnorm(h[row], next_w, eps)
//        writes next_bf16 (if non-null) and/or next_fp8 + scale_out (if non-null)
__global__ void resid_rmsnorm_kernel(uint16_t* __restrict__ h, const uint16_t* __restrict__ y,
                                     const uint16_t* __restrict__ post_w, const uint16_t* __restrict__ next_w,
                                     uint16_t* __restrict__ next_bf16, uint8_t* __restrict__ next_fp8,
                                     float* __restrict__ scale_out, const uint16_t* __restrict__ scalar_ptr,
                                     int dim, long long rows, float eps) {
    const long long row = (long long)blockIdx.x;
    if (row >= rows) return;
    __shared__ float smem[8];
    uint16_t* hr = h + row * dim;
    const uint16_t* yr = y + row * dim;

    // Pass 1: RMS of y
    float acc_y = 0.f;
    for (int j = threadIdx.x; j < dim; j += 256) {
        const float v = f32(yr[j]);
        acc_y += v * v;
    }
    const float r_y = rsqrtf(block_sum_256(acc_y, smem) / (float)dim + eps);
    const float sc = scalar_ptr ? f32(*scalar_ptr) : 1.0f;
    const bool has_scalar = (scalar_ptr != nullptr);
    const bool do_next = (next_bf16 != nullptr) || (next_fp8 != nullptr);

    // Pass 2: update h in-place, and simultaneously accumulate sum(h_new^2) if do_next
    float acc_h = 0.f;
    for (int j = threadIdx.x; j < dim; j += 256) {
        float yn = f32(yr[j]) * r_y;
        if (post_w) yn *= f32(post_w[j]);
        yn = f32(bf16_u16(yn));  // match reference BF16 norm output before residual add
        float hn = f32(bf16_u16(f32(hr[j]) + yn));
        if (has_scalar) hn = f32(bf16_u16(hn * sc));
        hr[j] = bf16_u16(hn);
        if (do_next) acc_h += hn * hn;
    }
    if (!do_next) return;

    const float r_h = rsqrtf(block_sum_256(acc_h, smem) / (float)dim + eps);
    if (next_bf16 != nullptr) {
        uint16_t* ob = next_bf16 + row * dim;
        for (int j = threadIdx.x; j < dim; j += 256) {
            float v = f32(hr[j]) * r_h;
            if (next_w) v *= f32(next_w[j]);
            ob[j] = bf16_u16(v);
        }
    }
    if (next_fp8 != nullptr) {
        float amax = 0.f;
        for (int j = threadIdx.x; j < dim; j += 256) {
            float v = f32(hr[j]) * r_h;
            if (next_w) v *= f32(next_w[j]);
            amax = nan_max(amax, fabsf(v));
        }
        const float row_amax = block_max_256(amax, smem);
        const float scale = fp8_row_scale(row_amax);
        const float inv_scale = 1.0f / scale;
        if (threadIdx.x == 0) scale_out[row] = scale;
        uint8_t* o8 = next_fp8 + row * dim;
        for (int j = threadIdx.x; j < dim; j += 256) {
            float v = f32(hr[j]) * r_h;
            if (next_w) v *= f32(next_w[j]);
            o8[j] = fp8_e4m3(v * inv_scale);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Fused GeGLU (gelu_tanh(gate) * up) from split-half [rows, 2*inter] -> BF16 or FP8
// ---------------------------------------------------------------------------
static __device__ __forceinline__ float gelu_tanh_f32(float x) {
    // Matches torch.nn.functional.gelu(x, approximate="tanh")
    const float k = 0.7978845608028654f;  // sqrt(2 / pi)
    return 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x * x * x)));
}

__global__ void geglu_bf16_kernel(const uint16_t* __restrict__ gate_up, uint16_t* __restrict__ out_bf16,
                                  int inter, long long rows) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = rows * (long long)inter;
    if (idx >= total) return;
    const long long row = idx / inter;
    const int j = (int)(idx - row * inter);
    const uint16_t* base = gate_up + row * (2LL * inter);
    const float g = f32(bf16_u16(gelu_tanh_f32(f32(base[j]))));
    const float u = f32(base[inter + j]);
    out_bf16[idx] = bf16_u16(g * u);
}

__global__ void geglu_fp8_kernel(const uint16_t* __restrict__ gate_up, uint8_t* __restrict__ out_fp8,
                                 float* __restrict__ scale_out, int inter, long long rows) {
    const long long row = (long long)blockIdx.x;
    if (row >= rows) return;
    __shared__ float smem[8];
    const uint16_t* base = gate_up + row * (2LL * inter);
    float amax = 0.f;
    for (int j = threadIdx.x; j < inter; j += 256) {
        const float v = gelu_tanh_f32(f32(base[j])) * f32(base[inter + j]);
        amax = nan_max(amax, fabsf(v));
    }
    const float row_amax = block_max_256(amax, smem);
    const float scale = fp8_row_scale(row_amax);
    const float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0) scale_out[row] = scale;

    uint8_t* yr = out_fp8 + row * (long long)inter;
    for (int j = threadIdx.x; j < inter; j += 256) {
        const float v = gelu_tanh_f32(f32(base[j])) * f32(base[inter + j]);
        yr[j] = fp8_e4m3(v * inv_scale);
    }
}

// ---------------------------------------------------------------------------
// 6. Fast dynamic per-row BF16 -> FP8 E4M3 quantization (e.g. o_proj input)
// ---------------------------------------------------------------------------
__global__ void quant_fp8_kernel(const uint16_t* __restrict__ x, uint8_t* __restrict__ out_fp8,
                                 float* __restrict__ scale_out, int dim, long long rows) {
    const long long row = (long long)blockIdx.x;
    if (row >= rows) return;
    __shared__ float smem[8];
    const uint16_t* xr = x + row * (long long)dim;
    float amax = 0.f;
    for (int j = threadIdx.x; j < dim; j += 256) {
        amax = nan_max(amax, fabsf(f32(xr[j])));
    }
    const float row_amax = block_max_256(amax, smem);
    const float scale = fp8_row_scale(row_amax);
    const float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0) scale_out[row] = scale;

    uint8_t* yr = out_fp8 + row * (long long)dim;
    for (int j = threadIdx.x; j < dim; j += 256) {
        yr[j] = fp8_e4m3(f32(xr[j]) * inv_scale);
    }
}

// ---------------------------------------------------------------------------
// 7. Fused QK-Norm + Optional k_eq_v V-Norm + RoPE from fused QKV/QK GEMM output
// ---------------------------------------------------------------------------
// Input `qkv`: [rows, total_heads * hd] where total_heads = q_heads + kv_heads + (has_v ? kv_heads : 0)
// Writes:
//   q_out: [rows, q_heads, hd]   (RMSNorm with q_norm_w + RoPE)
//   k_out: [rows, kv_heads, hd]  (RMSNorm with k_norm_w + RoPE)
//   v_out: [rows, kv_heads, hd]  (unscaled RMSNorm from V heads if has_v, else from K heads if k_eq_v)
// One warp (32 lanes) per (row, head). Each lane pairs j and j + hd/2 so rotate_half needs zero shuffles!
__global__ void qk_norm_rope_kernel(const uint16_t* __restrict__ qkv,
                                    const uint16_t* __restrict__ q_norm_w,
                                    const uint16_t* __restrict__ k_norm_w,
                                    const uint16_t* __restrict__ cos_t,
                                    const uint16_t* __restrict__ sin_t,
                                    uint16_t* __restrict__ q_out,
                                    uint16_t* __restrict__ k_out,
                                    uint16_t* __restrict__ v_out,
                                    long long rows, int q_heads, int kv_heads, int hd,
                                    int has_v, int k_eq_v, float eps) {
    const int total_heads = q_heads + kv_heads + (has_v ? kv_heads : 0);
    const long long warp_id = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const long long total_warps = rows * (long long)total_heads;
    if (warp_id >= total_warps) return;

    const long long row = warp_id / total_heads;
    const int h = (int)(warp_id - row * total_heads);
    const int half = hd >> 1;
    const uint16_t* xr = qkv + (row * (long long)total_heads + h) * (long long)hd;

    float acc = 0.f;
    for (int j = lane; j < half; j += 32) {
        const float a = f32(xr[j]);
        const float b = f32(xr[j + half]);
        acc += a * a + b * b;
    }
    const float r = rsqrtf(warp_sum(acc) / (float)hd + eps);

    if (h < q_heads) {
        // Q head: weighted norm + RoPE
        const uint16_t* cr = cos_t + row * (long long)hd;
        const uint16_t* sr = sin_t + row * (long long)hd;
        uint16_t* qo = q_out + (row * (long long)q_heads + h) * (long long)hd;
        for (int j = lane; j < half; j += 32) {
            const float t_lo = f32(bf16_u16(f32(xr[j]) * r * f32(q_norm_w[j])));
            const float t_hi = f32(bf16_u16(f32(xr[j + half]) * r * f32(q_norm_w[j + half])));
            qo[j]        = bf16_u16(t_lo * f32(cr[j])        - t_hi * f32(sr[j]));
            qo[j + half] = bf16_u16(t_hi * f32(cr[j + half]) + t_lo * f32(sr[j + half]));
        }
    } else if (h < q_heads + kv_heads) {
        // K head: optional unscaled V-norm (k_eq_v), plus weighted K-norm + RoPE
        const int kh = h - q_heads;
        const uint16_t* cr = cos_t + row * (long long)hd;
        const uint16_t* sr = sin_t + row * (long long)hd;
        uint16_t* ko = k_out + (row * (long long)kv_heads + kh) * (long long)hd;
        uint16_t* vo = k_eq_v ? (v_out + (row * (long long)kv_heads + kh) * (long long)hd) : nullptr;
        for (int j = lane; j < half; j += 32) {
            const float u_lo = f32(xr[j]) * r;
            const float u_hi = f32(xr[j + half]) * r;
            if (vo) {
                vo[j]        = bf16_u16(u_lo);
                vo[j + half] = bf16_u16(u_hi);
            }
            const float t_lo = f32(bf16_u16(u_lo * f32(k_norm_w[j])));
            const float t_hi = f32(bf16_u16(u_hi * f32(k_norm_w[j + half])));
            ko[j]        = bf16_u16(t_lo * f32(cr[j])        - t_hi * f32(sr[j]));
            ko[j + half] = bf16_u16(t_hi * f32(cr[j + half]) + t_lo * f32(sr[j + half]));
        }
    } else {
        // V head (sliding layers): unscaled RMSNorm
        const int vh = h - q_heads - kv_heads;
        uint16_t* vo = v_out + (row * (long long)kv_heads + vh) * (long long)hd;
        for (int j = lane; j < half; j += 32) {
            vo[j]        = bf16_u16(f32(xr[j]) * r);
            vo[j + half] = bf16_u16(f32(xr[j + half]) * r);
        }
    }
}

// ---------------------------------------------------------------------------
// C ABI entry points
// ---------------------------------------------------------------------------
extern "C" int bison_dequant(const void* packed, const void* scale, const void* scales, const void* levels, void* out,
                             int bits, long long n_units, void* stream) {
    const int block = 256;
    if (n_units <= 0) return 0;
    if (!packed || !scale || !scales || !levels || !out || bits < 1 || bits > 8) return (int)cudaErrorInvalidValue;
    dequant_kernel<<<(unsigned)((n_units + block - 1) / block), block, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)packed, (const uint8_t*)scale, (const float*)scales, (const float*)levels, (uint64_t*)out,
        bits, n_units);
    return (int)cudaGetLastError();
}

extern "C" int bison_rmsnorm(const void* x, const void* w, void* y, int dim, long long rows, float eps, void* stream) {
    const int block = 256;  // 8 rows per block
    if (rows <= 0) return 0;
    if (!x || !y || dim <= 0) return (int)cudaErrorInvalidValue;
    rmsnorm_kernel<<<(unsigned)((rows * 32 + block - 1) / block), block, 0, (cudaStream_t)stream>>>(
        (const uint16_t*)x, (const uint16_t*)w, (uint16_t*)y, dim, rows, eps);
    return (int)cudaGetLastError();
}

extern "C" int bison_rmsnorm_fp8(const void* x, const void* w, void* out_fp8, void* scale_out,
                                 int dim, long long rows, float eps, void* stream) {
    if (rows <= 0) return 0;
    if (!x || !out_fp8 || !scale_out || dim <= 0) return (int)cudaErrorInvalidValue;
    rmsnorm_fp8_kernel<<<(unsigned)rows, 256, 0, (cudaStream_t)stream>>>(
        (const uint16_t*)x, (const uint16_t*)w, (uint8_t*)out_fp8, (float*)scale_out, dim, rows, eps);
    return (int)cudaGetLastError();
}

extern "C" int bison_resid_rmsnorm(void* h, const void* y, const void* post_w, const void* next_w,
                                   void* next_bf16, void* next_fp8, void* scale_out, const void* scalar_ptr,
                                   int dim, long long rows, float eps, void* stream) {
    if (rows <= 0) return 0;
    if (!h || !y || dim <= 0 || (next_fp8 && !scale_out)) return (int)cudaErrorInvalidValue;
    resid_rmsnorm_kernel<<<(unsigned)rows, 256, 0, (cudaStream_t)stream>>>(
        (uint16_t*)h, (const uint16_t*)y, (const uint16_t*)post_w, (const uint16_t*)next_w,
        (uint16_t*)next_bf16, (uint8_t*)next_fp8, (float*)scale_out, (const uint16_t*)scalar_ptr,
        dim, rows, eps);
    return (int)cudaGetLastError();
}

extern "C" int bison_geglu_bf16(const void* gate_up, void* out_bf16, int inter, long long rows, void* stream) {
    const long long total = rows * (long long)inter;
    if (total <= 0) return 0;
    if (!gate_up || !out_bf16) return (int)cudaErrorInvalidValue;
    const int block = 256;
    geglu_bf16_kernel<<<(unsigned)((total + block - 1) / block), block, 0, (cudaStream_t)stream>>>(
        (const uint16_t*)gate_up, (uint16_t*)out_bf16, inter, rows);
    return (int)cudaGetLastError();
}

extern "C" int bison_geglu_fp8(const void* gate_up, void* out_fp8, void* scale_out,
                               int inter, long long rows, void* stream) {
    if (rows <= 0) return 0;
    if (!gate_up || !out_fp8 || !scale_out || inter <= 0) return (int)cudaErrorInvalidValue;
    geglu_fp8_kernel<<<(unsigned)rows, 256, 0, (cudaStream_t)stream>>>(
        (const uint16_t*)gate_up, (uint8_t*)out_fp8, (float*)scale_out, inter, rows);
    return (int)cudaGetLastError();
}

extern "C" int bison_quant_fp8(const void* x, void* out_fp8, void* scale_out,
                               int dim, long long rows, void* stream) {
    if (rows <= 0) return 0;
    if (!x || !out_fp8 || !scale_out || dim <= 0) return (int)cudaErrorInvalidValue;
    quant_fp8_kernel<<<(unsigned)rows, 256, 0, (cudaStream_t)stream>>>(
        (const uint16_t*)x, (uint8_t*)out_fp8, (float*)scale_out, dim, rows);
    return (int)cudaGetLastError();
}

extern "C" int bison_qk_norm_rope(const void* qkv, const void* q_norm_w, const void* k_norm_w,
                                  const void* cos_t, const void* sin_t,
                                  void* q_out, void* k_out, void* v_out,
                                  long long rows, int q_heads, int kv_heads, int hd,
                                  int has_v, int k_eq_v, float eps, void* stream) {
    const int total_heads = q_heads + kv_heads + (has_v ? kv_heads : 0);
    const long long total_warps = rows * (long long)total_heads;
    if (total_warps <= 0) return 0;
    if (!qkv || !q_norm_w || !k_norm_w || !cos_t || !sin_t || !q_out || !k_out || !v_out || hd <= 0 || (hd & 1)
        || (has_v && k_eq_v)) return (int)cudaErrorInvalidValue;
    const int block = 256;  // 8 warps per block
    qk_norm_rope_kernel<<<(unsigned)((total_warps * 32 + block - 1) / block), block, 0, (cudaStream_t)stream>>>(
        (const uint16_t*)qkv, (const uint16_t*)q_norm_w, (const uint16_t*)k_norm_w,
        (const uint16_t*)cos_t, (const uint16_t*)sin_t,
        (uint16_t*)q_out, (uint16_t*)k_out, (uint16_t*)v_out,
        rows, q_heads, kv_heads, hd, has_v, k_eq_v, eps);
    return (int)cudaGetLastError();
}
