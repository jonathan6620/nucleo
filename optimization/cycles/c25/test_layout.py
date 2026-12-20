"""CPU check of the tile transpose and scalar tail in gated_input.cuh."""

import unittest


class LayoutTest(unittest.TestCase):
    def test_every_tail(self) -> None:
        for rows in (*range(1, 33), 4095, 4096):
            with self.subTest(rows=rows):
                first = 4096
                total = first + rows
                seen = bytearray(rows * 128)
                for block in range((rows + 1) // 2):
                    start = block // 8 * 16
                    base = block % 8 * 16
                    full = start + 16 <= rows
                    # After transposition, read the source thread at [lane, group].
                    for thread in range(256):
                        group, lane = divmod(thread, 16)
                        source = lane * 16 + group if full else thread
                        row = start + source // 16 if full else block * 2 + source // 128
                        channel = base + source % 16 if full else source % 128
                        if row >= rows:
                            self.assertFalse(full)
                            continue
                        dst = (base + group if full else channel) * total + first
                        dst += start + lane if full else row
                        self.assertEqual(dst, channel * total + first + row)
                        seen[row * 128 + channel] += 1
                self.assertEqual(seen, bytes([1]) * len(seen))


if __name__ == "__main__":
    unittest.main()
