// C03 isolated FP32 triangle projection/gate intervention.
STACK_API int native_stack_set_candidate(int flags) {
  std::lock_guard<std::mutex> lock(stackMutex);
  stackError.clear();
  if (flags != 0 && flags != 4) return fail(-1, "C03 candidate must be 0 or 4");
  c03_triangle_enabled = flags == 4;
  return 0;
}
