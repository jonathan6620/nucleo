// Preserve the C18 reduction tree, including which squared term rounds first.
// An input warp processes four independent rows in groups of eight. For the
// unaligned transpose, adjacent lanes read eight adjacent rows per channel.
template <int Group>
__device__ __forceinline__ float packedReduce(float value) {
  constexpr unsigned mask = 0xffffffffu;
  if constexpr (Group == 32) {
    value = __fadd_rn(value, __shfl_xor_sync(mask, value, 2));
    value = __fadd_rn(value, __shfl_xor_sync(mask, value, 1));
    value = __fadd_rn(value, __shfl_xor_sync(mask, value, 16));
    value = __fadd_rn(value, __shfl_xor_sync(mask, value, 8));
    value = __fadd_rn(value, __shfl_xor_sync(mask, value, 4));
  } else if constexpr (Group == 8) {
    #pragma unroll
    for (int distance = 4; distance; distance >>= 1)
      value = __fadd_rn(value, __shfl_xor_sync(mask, value, distance));
  } else {
    // Logical channel bits 1 and 0 live at warp lane bits 4 and 3.
    value = __fadd_rn(value, __shfl_xor_sync(mask, value, 16));
    value = __fadd_rn(value, __shfl_xor_sync(mask, value, 8));
  }
  return value;
}

template <int Group>
__device__ __forceinline__ void packedNormRow(
    const Bf16* __restrict__ input, Bf16* __restrict__ output,
    unsigned total_rows, unsigned row_first, unsigned rows,
    const float* __restrict__ scale, const float* __restrict__ bias) {
  constexpr unsigned Count = 64 / Group;
  constexpr bool Input = Group == 8;
  const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned lane = threadIdx.x & 31;
  const unsigned row = Group == 4 ? (thread / 32) * 8 + lane % 8 : thread / Group;
  const unsigned start = Group == 4 ? lane / 8 : Input ? lane % 8 * Count : lane;
  // Every lane participates in the shuffles. Excess rows only read row zero.
  const unsigned src = row_first + (row < rows ? row : 0);
  float low[Count], high[Count], partial[Count];
  uint4 in0, in1;
  if constexpr (Input) {
    in0 = *reinterpret_cast<const uint4*>(input + src * 128 + start);
    in1 = *reinterpret_cast<const uint4*>(input + src * 128 + start + 64);
  }
  #pragma unroll
  for (int i = 0; i < Count; ++i) {
    if constexpr (Input) {
      const unsigned a[] = {in0.x, in0.y, in0.z, in0.w};
      const unsigned b[] = {in1.x, in1.y, in1.z, in1.w};
      low[i] = __bfloat162float(__ushort_as_bfloat16(a[i/2] >> (16*(i%2))));
      high[i] = __bfloat162float(__ushort_as_bfloat16(b[i/2] >> (16*(i%2))));
    } else {
      const unsigned c = start + i * Group;
      low[i] = __bfloat162float(input[c * total_rows + src]);
      high[i] = __bfloat162float(input[(c + 64) * total_rows + src]);
    }
    partial[i] = __fadd_rn(__fadd_rn(low[i], 0.0f), high[i]);
  }
  float sum = __fadd_rn(partial[0], partial[1]);
  #pragma unroll
  for (int i = 2; i < Count; ++i) sum = __fadd_rn(partial[i], sum);
  const float mean = c18Divide128(packedReduce<Group>(sum));
  #pragma unroll
  for (int i = 0; i < Count; ++i) {
    low[i] = __fsub_rn(low[i], mean);
    high[i] = __fsub_rn(high[i], mean);
    if constexpr (Group == 4)
      partial[i] = __fmaf_rn(high[i], high[i], __fmul_rn(low[i], low[i]));
    else
      partial[i] = __fmaf_rn(low[i], low[i], __fmul_rn(high[i], high[i]));
  }
  float sq = __fadd_rn(partial[0], partial[1]);
  #pragma unroll
  for (int i = 2; i < Count; ++i) sq = __fadd_rn(partial[i], sq);
  const float inverse = c18Rsqrt(__fadd_rn(c18Divide128(packedReduce<Group>(sq)), 1e-5f));
  if (row >= rows) return;
  unsigned lo[4] = {}, hi[4] = {};
  #pragma unroll
  for (int i = 0; i < Count; ++i) {
    const unsigned c = start + (Input ? i : i * Group);
    const Bf16 a = __float2bfloat16_rn(__fmaf_rn(__fmul_rn(low[i], inverse), scale[c], bias[c]));
    const Bf16 b = __float2bfloat16_rn(__fmaf_rn(__fmul_rn(high[i], inverse), scale[c+64], bias[c+64]));
    if constexpr (Input) {
      lo[i/2] |= unsigned(__bfloat16_as_ushort(a)) << (16*(i%2));
      hi[i/2] |= unsigned(__bfloat16_as_ushort(b)) << (16*(i%2));
    } else {
      output[row * 128 + c] = a;
      output[row * 128 + c + 64] = b;
    }
  }
  if constexpr (Input) {
    *reinterpret_cast<uint4*>(output + row * 128 + start) = make_uint4(lo[0],lo[1],lo[2],lo[3]);
    *reinterpret_cast<uint4*>(output + row * 128 + start + 64) = make_uint4(hi[0],hi[1],hi[2],hi[3]);
  }
}

template <bool ChannelMajor>
__global__ void norm128(const Bf16* input, Bf16* output, size_t total_rows,
                       size_t first, size_t rows, const float* scale, const float* bias) {
  if constexpr (!ChannelMajor)
    packedNormRow<8>(input, output, total_rows, first, rows, scale, bias);
  else if (total_rows % 16 == 0)
    packedNormRow<32>(input, output, total_rows, first, rows, scale, bias);
  else
    packedNormRow<4>(input, output, total_rows, first, rows, scale, bias);
}
