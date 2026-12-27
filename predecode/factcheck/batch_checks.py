"""Small standard-library tests for the packet and calibration rules."""

import base64
import json
from pathlib import Path
import unittest
import zlib
from batch_common import CAL, NTEST, N_PROJECTIONS, decide, digest, experiments, layout
from cpu_batch import BUNDLE


class Checks(unittest.TestCase):
    def test_program_files(self):
        for line in (
            Path("batch_code.sha256").read_text().splitlines()
            + Path("batch_plan.sha256").read_text().splitlines()
        ):
            sha, name = line.split()
            self.assertEqual(digest(Path(name).read_bytes()), sha)
        for name, (sha, data) in BUNDLE.items():
            raw = zlib.decompress(base64.b64decode(data))
            self.assertEqual(digest(raw), sha)
            self.assertEqual(raw, Path(name).read_bytes())

    def test_no_shared_neighbors(self):
        lengths = [10 + (i * 3) % 77 for i in range(NTEST)]
        locations = {}
        for name in ("A", "B", "S"):
            here = {}
            for ids, width in layout(lengths, name):
                for slot, i in enumerate(ids):
                    self.assertNotIn(i, here)
                    self.assertLessEqual(lengths[i], width)
                    here[i] = (slot, width, set(ids) - {i})
            self.assertEqual(sorted(here), list(range(NTEST)))
            locations[name] = here
        for i in range(NTEST):
            a, b, s = (locations[k][i] for k in ("A", "B", "S"))
            self.assertEqual(a[:2], b[:2])
            self.assertEqual(a[1], s[1])
            self.assertEqual(len(a[2]), 7)
            self.assertEqual(len(b[2]), 7)
            self.assertEqual(s[2], set())
            self.assertFalse(a[2] & b[2])

    def test_calibration_without_labels(self):
        metadata = [
            dict(index=i, shape=[768, 768], weight_relative_error=i / 1000) for i in range(N_PROJECTIONS)
        ]
        predictions = {str(i): dict(values=[float(abs(i - 4))] * CAL) for i in range(N_PROJECTIONS)}
        predictions.update(fp32=dict(values=[0.0] * CAL), u8=dict(values=[1.0] * CAL))
        choice = decide(predictions, metadata)
        self.assertEqual(choice["selected"], [4, 3])
        self.assertEqual(choice["weight"], [73, 72])
        self.assertFalse(set(choice["matched"]) & set(choice["selected"]))
        self.assertEqual(len(set(choice["matched"])), 2)
        jobs = experiments(choice)
        self.assertEqual(len(jobs), len({j[0] for j in jobs}))
        for count in (1, 2, 3):
            for slot in range(count):
                self.assertIn("mixed", [j[1] for j in jobs[slot::count]])
        metadata[4]["shape"] = [768, 1]
        self.assertEqual(decide(predictions, metadata)["matched"][0], 4)


if __name__ == "__main__":
    unittest.main()
