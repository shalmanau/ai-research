"""One-thread local NLI. Pinned quantized model, no repository code."""

import numpy as np
from tokenizers import Tokenizer
import onnxruntime as ort


def configured_tokenizer():
    tokenizer = Tokenizer.from_file("cache/nli/tokenizer.json")
    tokenizer.no_padding()
    tokenizer.enable_truncation(max_length=256)
    return tokenizer


def batch_arrays(enc, sel):
    length = max(len(enc[i].ids) for i in sel)
    shape = (len(sel), length)
    ids = np.ones(shape, dtype=np.int64)
    mask = np.zeros(shape, dtype=np.int64)
    for ii, j in enumerate(sel):
        e = enc[j]
        seq = e.ids
        assert all(e.attention_mask) and len(seq) == len(e.attention_mask)
        ids[ii, : len(seq)] = seq
        mask[ii, : len(seq)] = e.attention_mask
    assert np.all(ids[mask == 0] == 1)
    return ids, mask


class NLI:
    def __init__(self):
        cfg = ort.SessionOptions()
        cfg.intra_op_num_threads = 1
        cfg.inter_op_num_threads = 1
        cfg.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        cfg.add_session_config_entry("session.intra_op.allow_spinning", "0")
        cfg.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self.s = ort.InferenceSession(
            "cache/nli/onnx/model_qint8_avx512_vnni.onnx",
            sess_options=cfg,
            providers=["CPUExecutionProvider"],
        )
        self.t = configured_tokenizer()
        self.names = {x.name for x in self.s.get_inputs()}
        assert self.names <= {"input_ids", "attention_mask", "token_type_ids"}

    def __call__(self, pairs, batch=6):
        enc = self.t.encode_batch(pairs)
        self.last_pairs = len(enc)
        self.last_truncated = sum(bool(t.overflowing) for t in enc)
        rank = sorted(range(len(enc)), key=lambda i: len(enc[i].ids))
        out = np.zeros((len(enc), 3), dtype=np.float32)
        for k in range(0, len(enc), batch):
            sel = rank[k : k + batch]
            ids, mask = batch_arrays(enc, sel)
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.names:
                feeds["token_type_ids"] = np.zeros_like(ids)
            out[sel] = self.s.run(None, feeds)[0]
        out -= out.max(axis=1, keepdims=True)
        p = np.exp(out)
        return p / p.sum(axis=1, keepdims=True)
