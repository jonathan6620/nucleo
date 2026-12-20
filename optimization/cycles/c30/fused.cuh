// Output projection uses the normalized contraction (y), while the gate
// uses the original normalized pair (x). Never share these activation tiles.
namespace fused {

struct OutputTile {
  Tile main;
  uint4 x[64 * 4];
};

__device__ __forceinline__ void stageOutput(OutputTile& t, const Bf16* y, const Bf16* x,
                                             const Bf16* p, const Bf16* g,
                                             unsigned rows, unsigned k) {
  #pragma unroll
  for (unsigned copy = 0; copy < 2; ++copy) {
    const unsigned i = threadIdx.x + copy * 128;
    const unsigned r = i / 4, c = i % 4;
    const unsigned src = (r < rows ? r * 128 : 0) + k + c * 8;
    const unsigned dst = vectorIndex(r, c, 4);
    const unsigned wr = i / 8, wc = i % 8;
    const unsigned wsrc = (k + wr) * 128 + wc * 8;
    const unsigned wdst = vectorIndex(wr, wc, 8);
    copy16(t.main.x + dst, y + src, r < rows);
    copy16(t.x + dst, x + src, r < rows);
    copy16(t.main.projection + wdst, p + wsrc, true);
    copy16(t.main.gate + wdst, g + wsrc, true);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void residual(Bf16* z, Bf16* tap, unsigned offset,
                                         float p0, float p1, float g0, float g1) {
  // The update is rounded to BF16 before adding the residual. The pair is
  // aligned because both the row stride and the lane offsets are even.
  const Bf16 u0 = __float2bfloat16_rn(__fmul_rn(sigmoid(g0), p0));
  const Bf16 u1 = __float2bfloat16_rn(__fmul_rn(sigmoid(g1), p1));
  if (tap) {
    tap[offset] = u0;
    tap[offset+1] = u1;
  }
  z[offset] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(z[offset]), __bfloat162float(u0)));
  z[offset+1] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(z[offset+1]), __bfloat162float(u1)));
}

__global__ void output(const Bf16* y, const Bf16* x, const Bf16* p, const Bf16* g,
                       Bf16* z, Bf16* tap, unsigned rows) {
  __shared__ OutputTile tiles[2];
  const unsigned row = blockIdx.x * 64, col = blockIdx.y * 64;
  const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const unsigned wm = (warp / 2) * 32, wn = (warp % 2) * 32;
  float4 pv[2][4] = {}, gv[2][4] = {};
  stageOutput(tiles[0], y + row * 128, x + row * 128, p + col, g + col, rows - row, 0);
  #pragma unroll
  for (unsigned step = 0; step < 4; ++step) {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (step < 3)
      stageOutput(tiles[(step+1)&1], y + row*128, x + row*128, p + col, g + col,
                  rows - row, (step+1)*32);
    const OutputTile& t = tiles[step&1];
    #pragma unroll
    for (unsigned h = 0; h < 2; ++h) {
      uint4 ay[2], ax[2];
      #pragma unroll
      for (unsigned i = 0; i < 2; ++i) {
        const unsigned at = vectorIndex(wm + 16*i + lane%16, h*2 + lane/16, 4);
        ay[i] = matrix(t.main.x + at);
        ax[i] = matrix(t.x + at);
      }
      #pragma unroll
      for (unsigned j = 0; j < 2; ++j) {
        const unsigned at = vectorIndex(h*16 + lane%16, wn/8 + j*2 + lane/16, 8);
        const uint4 wp = transposed(t.main.projection + at), wg = transposed(t.main.gate + at);
        #pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
          mma(pv[i][j*2], ay[i], wp.x, wp.y);
          mma(pv[i][j*2+1], ay[i], wp.z, wp.w);
          mma(gv[i][j*2], ax[i], wg.x, wg.y);
          mma(gv[i][j*2+1], ax[i], wg.z, wg.w);
        }
      }
    }
  }
  #pragma unroll
  for (unsigned i = 0; i < 2; ++i) {
    const unsigned r = row + wm + i*16 + lane/4;
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
      const unsigned at = r*128 + col + wn + j*8 + (lane%4)*2;
      const float4 u = pv[i][j], v = gv[i][j];
      if (r < rows) residual(z, tap, at, u.x, u.y, v.x, v.y);
      if (r+8 < rows) residual(z, tap, at+8*128, u.z, u.w, v.z, v.w);
    }
  }
}

inline void launchOutput(const Bf16* y, const Bf16* x, const Weights& w, Bf16* z,
                         size_t first, unsigned count, Bf16* tap = nullptr) {
  const size_t offset = first * kChannels;
  output<<<dim3((count+63)/64, 2), 128, 0, state.stream>>>(
      y, x+offset, w.output_projection, w.output_gate, z+offset, tap ? tap+offset : nullptr, count);
  cudaCheck(cudaPeekAtLastError(), "fused output projection and gate");
}

}  // namespace fused
