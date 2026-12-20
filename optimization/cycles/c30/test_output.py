"""Verify that each lane's two FP32 accumulators cover one aligned residual pair."""

import unittest


class OutputLayoutTest(unittest.TestCase):
    def test_chunk_and_tail(self) -> None:
        for count in (1, 7, 8, 9, 63, 64, 65, 511, 513, 4096):
            seen = bytearray(count * 128)
            for row in range(0, count, 64):
                for col in (0, 64):
                    for t in range(128):
                        warp, lane = divmod(t, 32)
                        for i in range(2):
                            r = row + (warp // 2) * 32 + 16 * i + lane // 4
                            for j in range(4):
                                c = col + (warp % 2) * 32 + j * 8 + (lane % 4) * 2
                                for y in (r, r + 8):
                                    if y < count:
                                        at = y * 128 + c
                                        seen[at] += 1
                                        seen[at + 1] += 1
            self.assertEqual(seen, bytes([1]) * len(seen))


if __name__ == "__main__":
    unittest.main()
