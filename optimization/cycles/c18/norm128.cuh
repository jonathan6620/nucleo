// C18: reproduce the arithmetic order of the pinned CuEq 0.9.1/Triton 3.4
// sm89 LayerNorm artifacts. Included inside namespace c16_triangle only.
// The launch, buffers, FP32 affine parameters and BF16 stores are unchanged.

__device__ __forceinline__ float c18Divide128(float value) {
  float result;
  asm("div.full.f32 %0, %1, %2;" : "=f"(result) : "f"(value), "f"(128.0f));
  return result;
}

__device__ __forceinline__ float c18Rsqrt(float value) {
  float result;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(value));
  return result;
}

template <int Group>
__device__ __forceinline__ float c18Reduce(float value) {
  constexpr unsigned mask = Group == 32 ? 0xffffffffu : ((1u << (Group & 31)) - 1u);
  if constexpr (Group == 32) {
    // Aligned DBN->BND: first four adjacent channels within a source warp,
    // then the eight source warps. These are CHANNEL xor distances.
    value = __fadd_rn(value, __shfl_xor_sync(mask, value, 2));
    value = __fadd_rn(value, __shfl_xor_sync(mask, value, 1));
    value = __fadd_rn(value, __shfl_xor_sync(mask, value, 16));
    value = __fadd_rn(value, __shfl_xor_sync(mask, value, 8));
    value = __fadd_rn(value, __shfl_xor_sync(mask, value, 4));
  } else {
#pragma unroll
    for (int distance = Group / 2; distance; distance >>= 1)
      value = __fadd_rn(value, __shfl_xor_sync(mask, value, distance));
  }
  return value;
}

template <bool ChannelMajor, int Group, int Count, int Stride, bool FirstSquareFused>
__device__ __forceinline__ void c18NormRow(
    const Bf16* __restrict__ input, Bf16* __restrict__ output,
    size_t total_rows, size_t row_first, size_t row,
    const float* __restrict__ scale, const float* __restrict__ bias) {
  const int lane = threadIdx.x & 31;
  if (lane >= Group) return;
  const int first_channel = ChannelMajor ? lane : lane * Count;
  float low[Count], high[Count], partial[Count];
#pragma unroll
  for (int i = 0; i < Count; ++i) {
    const size_t c = first_channel + i * Stride;
    const size_t lo = ChannelMajor ? c * total_rows + row_first + row
                                  : (row_first + row) * kChannels + c;
    const size_t hi = ChannelMajor ? (c + 64) * total_rows + row_first + row
                                  : (row_first + row) * kChannels + c + 64;
    low[i] = __bfloat162float(input[lo]);
    high[i] = __bfloat162float(input[hi]);
    // Preserve the initial zero accumulation present in the CuEq PTX.
    partial[i] = __fadd_rn(__fadd_rn(low[i], 0.0f), high[i]);
  }
  float sum = __fadd_rn(partial[0], partial[1]);
#pragma unroll
  for (int i = 2; i < Count; ++i) sum = __fadd_rn(partial[i], sum);
  const float mean = c18Divide128(c18Reduce<Group>(sum));
#pragma unroll
  for (int i = 0; i < Count; ++i) {
    low[i] = __fsub_rn(low[i], mean);
    high[i] = __fsub_rn(high[i], mean);
    // Unrolled layouts fuse the FIRST square into the rounded second square.
    // The unaligned channel-major artifact retains the two-iteration loop.
    if constexpr (FirstSquareFused)
      partial[i] = __fmaf_rn(low[i], low[i], __fmul_rn(high[i], high[i]));
    else
      partial[i] = __fmaf_rn(high[i], high[i], __fmul_rn(low[i], low[i]));
  }
  float sum_squared = __fadd_rn(partial[0], partial[1]);
#pragma unroll
  for (int i = 2; i < Count; ++i) sum_squared = __fadd_rn(partial[i], sum_squared);
  const float variance = c18Divide128(c18Reduce<Group>(sum_squared));
  const float inverse = c18Rsqrt(__fadd_rn(variance, 1e-5f));
#pragma unroll
  for (int i = 0; i < Count; ++i) {
    const int c = first_channel + i * Stride;
    const float lo = __fmaf_rn(__fmul_rn(low[i], inverse), scale[c], bias[c]);
    const float hi = __fmaf_rn(__fmul_rn(high[i], inverse), scale[c + 64], bias[c + 64]);
    output[row * kChannels + c] = __float2bfloat16_rn(lo);
    output[row * kChannels + c + 64] = __float2bfloat16_rn(hi);
  }
}

template <bool ChannelMajor>
__global__ void norm128(const Bf16* __restrict__ input, Bf16* __restrict__ output,
                       size_t total_rows, size_t row_first, size_t rows,
                       const float* __restrict__ scale, const float* __restrict__ bias) {
  const size_t row = static_cast<size_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (row >= rows) return;
  if constexpr (!ChannelMajor) {
    // BVX3/RMTCD PTX: eight adjacent pairs per lane; xor 4,2,1.
    c18NormRow<false, 8, 8, 1, true>(input, output, total_rows, row_first, row, scale, bias);
  } else if ((total_rows & 15) == 0) {
    // X35D PTX: pair channels c/c+32 before the two-stage group reduction.
    c18NormRow<true, 32, 2, 32, true>(input, output, total_rows, row_first, row, scale, bias);
  } else {
    // 4XTQ PTX: sixteen stride-four pairs per lane; xor 2,1.
    c18NormRow<true, 4, 16, 4, false>(input, output, total_rows, row_first, row, scale, bias);
  }
}

