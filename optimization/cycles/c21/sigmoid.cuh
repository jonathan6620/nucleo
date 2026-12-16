// C21: scalar sequence from every recovered CuEq gated-GEMM PTX variant.
// Included inside namespace c16_triangle in place of its sigmoid helper only.
// Keep the exact log2(e) bits, non-FTZ exponential and div.full semantics.
__device__ __forceinline__ float sigmoid(float value) {
  float result;
  asm("{\n\t"
      ".reg .f32 negative, scaled, exponential, denominator;\n\t"
      "sub.f32 negative, 0f00000000, %1;\n\t"
      "mul.f32 scaled, negative, 0f3fb8aa3b;\n\t"
      "ex2.approx.f32 exponential, scaled;\n\t"
      "add.f32 denominator, exponential, 0f3f800000;\n\t"
      "div.full.f32 %0, 0f3f800000, denominator;\n\t"
      "}"
      : "=f"(result) : "f"(value));
  return result;
}

