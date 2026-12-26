"""Small deterministic tests. No benchmark performance is inspected."""

import unittest
import numpy as np
import pandas as pd
from corpus import rag_spans, frank_text
from features import Evidence, closest
from methods import frame, fit_models, score, queue_features, ordering
from budget import measures, replicate_metrics, LABELS


class Checks(unittest.TestCase):
    def test_padding_mask(self):
        from nli import configured_tokenizer, batch_arrays

        tok = configured_tokenizer()
        pairs = [("A.", "B."), ("Lena visited Oxford many times.", "Lena went to Oxford.")]
        enc = tok.encode_batch(pairs)
        self.assertLess(len(enc[0].ids), len(enc[1].ids))
        ids, mask = batch_arrays(enc, [0, 1])
        for i, pair in enumerate(pairs):
            exact = tok.encode(*pair)
            self.assertListEqual(ids[i][mask[i] == 1].tolist(), exact.ids)
            self.assertTrue(np.all(ids[i][mask[i] == 0] == 1))
        self.assertGreater((mask[0] == 0).sum(), 0)

    def test_offsets(self):
        row = {"response": "  A flight costs £30.\nThe other ticket costs £3.  ", "labels": []}
        for amount, implicit in [("£30", False), ("£3.", True)]:
            i = row["response"].index(amount)
            row["labels"].append(
                dict(
                    text=amount,
                    start=i,
                    end=i + len(amount),
                    label_type="Evident Conflict",
                    implicit_true=implicit,
                )
            )
        out = rag_spans(row)
        self.assertEqual([x[2:] for x in out], [[1, 1, 1], [0, 1, 0]])
        text, spans = frank_text(
            {
                "summary_sentences": ["First.", "Second."],
                "summary_sentences_annotations": [
                    {"a": ["NoE"], "b": ["RelE"], "c": ["EntE"]},
                    {"a": ["NoE"], "b": ["NoE"], "c": ["EntE", "RelE"]},
                ],
            }
        )
        self.assertEqual(text, "First. Second.")
        self.assertEqual([x[2] for x in spans], [1, 0])

    def test_pairs(self):
        self.assertEqual(closest([(1, 2)], [(1, 3), (1, 12)]), 1)
        self.assertGreater(closest([(1, 1)], [(0, 1)]), 100)
        x = dict(
            source="dummy",
            task="QA",
            domain="demo",
            question="Who received it?",
            passages=["Aida accepted 17 coins.", "Leo received 35 tokens."],
        )
        e = Evidence(x)

        def risk(s):
            m, d, _ = e.features(dict(id="dummy", model="none", text=s, spans=[[0, len(s), 0, 0, 0]]), 0)
            return d

        self.assertEqual(risk("Aida accepted 17 coins.")["pair_isolated"], 0.0)
        self.assertGreater(risk("Aida accepted 35 coins.")["pair_isolated"], 0.0)
        self.assertEqual(risk("Aida accepted 35 coins.")["unseen_ratio"], 0.0)

    def test_multiplicity(self):
        # Exhaustive short resamples, including a quota that cuts through repeated sentences.
        base = pd.DataFrame(
            dict(
                source=[0, 0, 0, 1, 1, 2],
                answer=[1, 1, 1, 2, 2, 3],
                words=[15, 1, 2, 2, 3, 7],
                tie=[6, 2, 1, 3, 4, 5],
                y=[1, 0, 1, 1, 0, 1],
                yall=[1, 0, 1, 1, 0, 1],
                conflict=[1, 0, 1, 1, 0, 1],
            )
        )
        score = np.array([0.2, 0.7, 0.9, 0.3, 0.9, 0.2])
        counts = np.array([[1, 1, 1], [3, 0, 0], [1, 2, 0], [0, 2, 1], [0, 0, 3]])
        for f in [0.1, 0.4, 0.7]:
            sampled = replicate_metrics(base, score, base.source.to_numpy(), counts, f)
            for i, c in enumerate(counts):
                chunks = []
                for g, times in enumerate(c):
                    for j in range(times):
                        part = base.loc[base.source == g].copy()
                        part["answer"] += 100 * j
                        chunks.append(part)
                val = pd.concat(chunks)
                m = measures(val, score[val.index], f)
                np.testing.assert_allclose(sampled[i], [m[k] for k in LABELS])

    def test_trace_and_implementation(self):
        import audit
        import experiment
        from budget import contrasts
        from pathlib import Path
        import contextlib
        import io
        import tempfile

        fit = frame("fit", 4)
        fit["y"] = (np.arange(len(fit)) % 4 == 0).astype(int)
        fit["yall"] = fit.y
        fit["conflict"] = fit.y
        scores = score(fit, fit_models(fit))
        olda, olde = audit.OUT, experiment.OUT
        try:
            with tempfile.TemporaryDirectory() as tmp:
                audit.OUT = experiment.OUT = Path(tmp)
                with contextlib.redirect_stdout(io.StringIO()):
                    experiment.export_metrics("pilot", fit, scores)
                    experiment.additional_metrics("pilot", fit, scores)
                self.assertTrue((Path(tmp) / "pilot_groups.csv").exists())
                self.assertGreater(audit.verify("pilot"), 0)
                changes = list(audit.mechanism("pilot"))
                self.assertTrue(len(changes) == 2)
                for row in changes:
                    self.assertEqual(row["change"], row["newly_caught"] - row["missed_from_base"])
                stats = contrasts(fit, scores, [("base", "base")], reps=15)
                np.testing.assert_allclose(stats[["lo", "hi", "delta"]].values, 0)
        finally:
            audit.OUT, experiment.OUT = olda, olde

    def test_model_smoke(self):
        # Smoke-test labels are artificial, so no held-out scores are consulted.
        dat = frame("fit", 4)
        dat["y"] = np.arange(len(dat)) % 3 == 0
        models = fit_models(dat, True)
        absent = dat.drop(columns=["y", "yall", "conflict", "model"])
        scores = score(absent, models)
        self.assertTrue(np.isfinite(scores.to_numpy()).all())
        k, _, groups = queue_features(absent, scores.base.to_numpy())
        for g in groups:
            self.assertTrue((np.diff(scores.first_error.to_numpy()[g]) <= 0).all())
            self.assertTrue((np.diff(scores.independent.to_numpy()[g]) <= 1.0e-10).all())
            self.assertTrue((np.diff(scores.one.to_numpy()[g]) <= 1.0e-10).all())
        target = queue_features(dat, scores.base.to_numpy(), True)[1]
        self.assertEqual(target.sum(), dat.groupby("answer").y.max().sum())


if __name__ == "__main__":
    unittest.main()
