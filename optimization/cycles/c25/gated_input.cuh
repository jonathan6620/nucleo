// One 256-thread block transposes a 16 x 16 tile. The existing launch
// provides eight blocks per 16 complete rows, with two rows per tail block.
__global__ void gatedInput(const float* __restrict__ projection, const float* __restrict__ gate,
                           const float* __restrict__ mask, Bf16* __restrict__ a,
                           Bf16* __restrict__ b, size_t total_rows, size_t row_first,
                           size_t rows, bool incoming) {
  static_assert(kChannels == 128, "Input gate expects 128 interleaved channel pairs");
  const unsigned lane = threadIdx.x % 16;
  const unsigned group = threadIdx.x / 16;
  const unsigned tile_row = (blockIdx.x / 8) * 16;
  const unsigned tile_channel = (blockIdx.x % 8) * 16;
  // Uniform across the block. For partial tiles keep the scalar indexing so
  // odd chunk sizes require neither extra blocks nor padded global accesses.
  const bool full = tile_row + 16 <= rows;
  const unsigned row = full ? tile_row + group : blockIdx.x * 2 + threadIdx.x / 128;
  if (row >= rows) return;
  const unsigned channel = full ? tile_channel + lane : threadIdx.x % 128;
  const unsigned index = row * kChannels + channel;
  const float2 p = reinterpret_cast<const float2*>(projection)[index];
  const float2 g = reinterpret_cast<const float2*>(gate)[index];
  const float m = mask[row_first + row];
  const Bf16 x = __float2bfloat16_rn(__fmul_rn(__fmul_rn(sigmoid(g.x), p.x), m));
  const Bf16 y = __float2bfloat16_rn(__fmul_rn(__fmul_rn(sigmoid(g.y), p.y), m));
  Bf16 av = incoming ? y : x;
  Bf16 bv = incoming ? x : y;
  if (full) {
    __shared__ unsigned packed[16][17];
    packed[group][lane] = unsigned(__bfloat16_as_ushort(av)) |
                          (unsigned(__bfloat16_as_ushort(bv)) << 16);
    __syncthreads();
    const unsigned pair = packed[lane][group];
    av = __ushort_as_bfloat16(static_cast<unsigned short>(pair));
    bv = __ushort_as_bfloat16(static_cast<unsigned short>(pair >> 16));
  }
  const size_t dst = (full ? tile_channel + group : channel) * total_rows +
                     row_first + (full ? tile_row + lane : row);
  a[dst] = av;
  b[dst] = bv;
}
