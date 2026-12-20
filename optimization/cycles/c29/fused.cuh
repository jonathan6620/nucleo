// Input projection and gate share the normalized activation tile. Each block
// produces 64 rows of 32 interleaved channel pairs. K is always 128.
namespace fused {

__device__ __forceinline__ unsigned vectorIndex(unsigned row, unsigned col, unsigned width) {
  return row * width + (col ^ (row % width));
}

__device__ __forceinline__ unsigned address(const void* ptr) {
  return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void copy16(uint4* dest, const Bf16* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
               :: "r"(address(dest)), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

struct Tile {
  uint4 x[64 * 4];
  uint4 projection[32 * 8];
  uint4 gate[32 * 8];
};

// Stage 32 reduction channels at a time. Keep all source addresses valid
// even for the zero-filled last rows.
__device__ __forceinline__ void stage(Tile& tile, const Bf16* x, const Bf16* p,
                                     const Bf16* g, unsigned rows, unsigned k) {
  #pragma unroll
  for (unsigned copy = 0; copy < 2; ++copy) {
    const unsigned i = threadIdx.x + copy * 128;
    const unsigned r = i / 4, c = i % 4;
    const unsigned wr = i / 8, wc = i % 8;
    const unsigned src = (k + wr) * 256 + wc * 8;
    const unsigned dst = vectorIndex(wr, wc, 8);
    copy16(tile.x + vectorIndex(r, c, 4),
           x + (r < rows ? r * 128 : 0) + k + c * 8, r < rows);
    copy16(tile.projection + dst, p + src, true);
    copy16(tile.gate + dst, g + src, true);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ uint4 matrix(const uint4* ptr) {
  uint4 v;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(address(ptr)) : "memory");
  return v;
}

__device__ __forceinline__ uint4 transposed(const uint4* ptr) {
  uint4 v;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(address(ptr)) : "memory");
  return v;
}

__device__ __forceinline__ void mma(float4& d, uint4 a, unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned packedIndex(unsigned r, unsigned c) {
  return c * 64 + (r ^ ((c & 3) * 8));
}

__device__ __forceinline__ unsigned gated(float p, float g, float m) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(__fmul_rn(sigmoid(g), p), m)));
}

__global__ void input(const Bf16* x, const Bf16* p, const Bf16* g,
                      const float* mask, Bf16* a, Bf16* b, unsigned rows, bool incoming) {
  static_assert(kChannels == 128);
  __shared__ union { Tile tiles[2]; unsigned packed[32 * 64]; } shared;
  const unsigned row = blockIdx.x * 64, col = blockIdx.y * 64;
  const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const unsigned wm = (warp / 2) * 32, wn = (warp % 2) * 32;
  float4 pv[2][4] = {}, gv[2][4] = {};
  stage(shared.tiles[0], x + row * 128, p + col, g + col, rows - row, 0);
  #pragma unroll
  for (unsigned step = 0; step < 4; ++step) {
    // All warps finish reading a stage before the block reuses that slot.
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (step < 3)
      stage(shared.tiles[(step + 1) & 1], x + row * 128, p + col, g + col,
            rows - row, (step + 1) * 32);
    const Tile& t = shared.tiles[step & 1];
    #pragma unroll
    for (unsigned h = 0; h < 2; ++h) {
      uint4 act[2];
      #pragma unroll
      for (unsigned i = 0; i < 2; ++i)
        act[i] = matrix(t.x + vectorIndex(wm + 16 * i + lane % 16, h * 2 + lane / 16, 4));
      #pragma unroll
      for (unsigned j = 0; j < 2; ++j) {
        const unsigned at = vectorIndex(h * 16 + lane % 16, wn / 8 + j * 2 + lane / 16, 8);
        const uint4 wp = transposed(t.projection + at), wg = transposed(t.gate + at);
        #pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
          mma(pv[i][j*2], act[i], wp.x, wp.y);
          mma(pv[i][j*2+1], act[i], wp.z, wp.w);
          mma(gv[i][j*2], act[i], wg.x, wg.y);
          mma(gv[i][j*2+1], act[i], wg.z, wg.w);
        }
      }
    }
  }
  __syncthreads();
  #pragma unroll
  for (unsigned i = 0; i < 2; ++i) {
    const unsigned r = wm + 16 * i + lane / 4;
    const float m0 = row + r < rows ? mask[row + r] : 0;
    const float m1 = row + r + 8 < rows ? mask[row + r + 8] : 0;
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
      const unsigned c = wn / 2 + 4 * j + lane % 4;
      const float4 u = pv[i][j], v = gv[i][j];
      shared.packed[packedIndex(r, c)] = gated(u.x, v.x, m0) | (gated(u.y, v.y, m0) << 16);
      shared.packed[packedIndex(r + 8, c)] = gated(u.z, v.z, m1) | (gated(u.w, v.w, m1) << 16);
    }
  }
  __syncthreads();
  // Incoming weights swap the two interleaved columns. Restore original A/B.
  const unsigned r = threadIdx.x % 64;
  if (row + r >= rows) return;
  #pragma unroll
  for (unsigned j = 0; j < 16; ++j) {
    const unsigned c = threadIdx.x / 64 + 2 * j;
    const unsigned pair = shared.packed[packedIndex(r, c)];
    const unsigned dst = (col / 2 + c) * rows + row + r;
    a[dst] = __ushort_as_bfloat16(static_cast<unsigned short>(incoming ? pair >> 16 : pair));
    b[dst] = __ushort_as_bfloat16(static_cast<unsigned short>(incoming ? pair : pair >> 16));
  }
}

inline void launchInput(const Bf16* x, const Weights& w, const float* mask, Bf16* a,
                        Bf16* b, unsigned rows, bool incoming) {
  input<<<dim3((rows + 63) / 64, 4), 128, 0, state.stream>>>(
      x, w.projection, w.gate, mask, a, b, rows, incoming);
  cudaCheck(cudaPeekAtLastError(), "fused input projection and gate");
}

}  // namespace fused
