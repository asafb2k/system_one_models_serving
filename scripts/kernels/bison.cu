// CUDA kernels of scripts/bison_engine.py, launched on the caller's current PyTorch stream, so each is ordered with
// the PyTorch operations around it.
#include <cuda_runtime.h>
#include <stdint.h>

static __device__ __forceinline__ uint64_t bf16(float f) {  // float32 -> bfloat16 bits, round to nearest even
    uint32_t x = __float_as_uint(f);
    if ((x & 0x7FFFFFFFu) > 0x7F800000u) return (uint64_t)((x >> 16) | 0x0040u);  // NaN stays NaN
    x += 0x7FFFu + ((x >> 16) & 1u);
    return (uint64_t)(x >> 16);
}

static __device__ __forceinline__ float f32(uint16_t v) { return __uint_as_float((uint32_t)v << 16); }

// Expand packed weight codes into bfloat16 weights (format: scripts/bison_quant.py).
//
//   out[e] = bfloat16(levels[code[e]] * scales[scale[e / 64]])        computed in float32
//
// One thread handles one unit: `bits` bytes in (8 codes), 16 bytes out (8 weights, written as two 64-bit words), so
// the threads of a warp read and write contiguous memory.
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

// Gemma's RMS norm over the last axis of bfloat16 rows, computed in float32 like the reference:
//
//   y[r, j] = bfloat16(x[r, j] * rsqrt(mean_j(x[r, j]^2) + eps) * w[j])        (w optional)
//
// One warp per row: lane l takes elements l, l + 32, ..., so each step of the warp reads 64 contiguous bytes. y may
// be x: a lane writes only elements it alone reads, after the warp has finished the sum.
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
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    const float r = rsqrtf(acc / (float)dim + eps);
    uint16_t* yr = y + row * dim;
    for (int j = lane; j < dim; j += 32) {
        float v = f32(xr[j]) * r;
        if (w) v *= f32(w[j]);
        yr[j] = (uint16_t)bf16(v);
    }
}

extern "C" int bison_dequant(const void* packed, const void* scale, const void* scales, const void* levels, void* out,
                             int bits, long long n_units, void* stream) {
    const int block = 256;
    if (n_units <= 0) return 0;
    dequant_kernel<<<(unsigned)((n_units + block - 1) / block), block, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)packed, (const uint8_t*)scale, (const float*)scales, (const float*)levels, (uint64_t*)out,
        bits, n_units);
    return (int)cudaGetLastError();
}

extern "C" int bison_rmsnorm(const void* x, const void* w, void* y, int dim, long long rows, float eps, void* stream) {
    const int block = 256;  // 8 rows per block
    if (rows <= 0) return 0;
    rmsnorm_kernel<<<(unsigned)((rows * 32 + block - 1) / block), block, 0, (cudaStream_t)stream>>>(
        (const uint16_t*)x, (const uint16_t*)w, (uint16_t*)y, dim, rows, eps);
    return (int)cudaGetLastError();
}
