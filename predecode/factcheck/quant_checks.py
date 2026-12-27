"""Standard-library guard checks for the two-layout screening program."""

import base64
import math
from pathlib import Path
import unittest
import zlib
from cpu_quant import BUNDLE, PINS
from batch_common import digest, PINNED
from quant_common import CAL, GROUPS, select, select_without_reference, sensitive


class Checks(unittest.TestCase):
    def test_program_files(self):
        for name in ("quant_code.sha256", "quant_plan.sha256"):
            for line in Path(name).read_text().splitlines():
                sha, path = line.split()
                self.assertEqual(digest(Path(path).read_bytes()), sha)
        self.assertEqual(PINS, PINNED)
        for name, (sha, data) in BUNDLE.items():
            raw = zlib.decompress(base64.b64decode(data))
            self.assertEqual(digest(raw), sha)
            self.assertEqual(raw, Path(name).read_bytes())

    def test_constant_and_corresponding_pairs(self):
        self.assertEqual(sensitive([0.5] * (2 * CAL))["ratio"], 1.0e6)
        sequence = [i % 2 for i in range(CAL)]
        self.assertEqual(sensitive(2 * sequence)["ratio"], 0.0)
        odd = sensitive(sequence + list(reversed(sequence)))
        self.assertGreater(odd["ratio"], 1.0)
        self.assertEqual(odd["within"], 1.0)

    def test_selection_has_no_reference_argument(self):
        groups = [dict(index=i, signature="qk") for i in range(GROUPS)]
        left = [float(i % 2) for i in range(CAL)]
        right = list(reversed(left))
        single = {str(i): dict(values=left + right) for i in range(GROUPS)}
        single["4"] = dict(values=left + left)
        single["10"] = dict(values=right + right)
        single["3"] = dict(values=[5.0] * (2 * CAL))
        result = select_without_reference(single, groups)
        self.assertEqual(result["selected"], [4, 10])
        self.assertEqual(result["order"][-1], 3)
        self.assertFalse(set(result["selected"]) & set(result["matched"]))
        for key in ("4", "10"):
            controls = select(dict(u8=single["0"], fp32=single[key], **single), groups)
            self.assertEqual(controls["oracle"][0], int(key))
            self.assertEqual(controls["selected"], result["selected"])


if __name__ == "__main__":
    unittest.main()
