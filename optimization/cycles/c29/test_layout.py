"""CPU checks for the fused Tensor Core input tile and launch substitution."""

import unittest


class TileTest(unittest.TestCase):
    def test_staging(self) -> None:
        for rows, width in ((64, 4), (32, 8)):
            destinations = {
                r * width + (c ^ (r % width)) for r in range(rows) for c in range(width)
            }
            self.assertEqual(destinations, set(range(256)))

    def test_fragments(self) -> None:
        # Four m16n8 fragments across N, two along M per warp. Every
        # accumulator pair must reach the corresponding channel and row.
        packed: dict[int, tuple[int, int]] = {}
        for t in range(128):
            warp, lane = divmod(t, 32)
            for i in range(2):
                for j in range(4):
                    for half in range(2):
                        row = warp // 2 * 32 + 16 * i + lane // 4 + 8 * half
                        ch = warp % 2 * 16 + 4 * j + lane % 4
                        index = 64 * ch + (row ^ ((ch & 3) * 8))
                        self.assertNotIn(index, packed)
                        packed[index] = row, ch
        for t in range(128):
            for j in range(16):
                row = t % 64
                ch = t // 64 + 2 * j
                self.assertEqual(
                    packed.pop(64 * ch + (row ^ ((ch & 3) * 8))), (row, ch)
                )
        self.assertFalse(packed)

    def test_partial_global_tile(self) -> None:
        for count in range(1, 65):
            first = 2 * 64
            rows = first + count
            addresses = {
                c * rows + first + r
                for r in range(64)
                if first + r < rows
                for c in range(128)
            }
            self.assertEqual(len(addresses), 128 * count)
            self.assertEqual(max(addresses), 128 * rows - 1)


if __name__ == "__main__":
    unittest.main()
