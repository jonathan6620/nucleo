"""Check physical lane mapping against the original logical reduction partners."""

import unittest


class PackedNormTest(unittest.TestCase):
    def test_layout_and_shuffle(self) -> None:
        for group in (4, 8, 32):

            def coord(thread: int) -> tuple[int, int]:
                if group == 4:
                    return thread // 32 * 8 + thread % 8, thread % 32 // 8
                return divmod(thread, group)

            rows = 256 // group
            self.assertEqual(
                {coord(t) for t in range(256)},
                {(r, g) for r in range(rows) for g in range(group)},
            )
            for bit in range(group.bit_length() - 1):
                for t in range(256):
                    r, g = coord(t)
                    other = t ^ (1 << (bit + 3 if group == 4 else bit))
                    self.assertEqual((r, g ^ (1 << bit)), coord(other))


if __name__ == "__main__":
    unittest.main()
