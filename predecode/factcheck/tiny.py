"""Small specialist comparator using the official English paired prompt format.

Formatting follows KRLabsOrg/LettuceDetect tree af01c27417, not the longer
RAGTruth prompt string stored alongside each generation. Only answer tokens
enter the scores. No model-specific Python code is imported from the hub.
"""

import numpy as np
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
from transformers import AutoModelForTokenClassification, AutoTokenizer


def prompt(x):
    ctx = "\n".join(f"passage {i+1}: {p}" for i, p in enumerate(x["passages"]))
    if not x["question"]:
        return f"Summarize the following text:\n{ctx}\noutput:"
    return (
        f"Briefly answer the following question:\n{x['question']}\n"
        f"Bear in mind that your response should be strictly based on the following {len(x['passages'])} passages:\n{ctx}\n"
        'In case the passages do not contain the necessary information to answer the question, please reply with: "Unable to answer based on given passages."\noutput:'
    )


class Tiny:
    def __init__(self):
        folder = "cache/tiny"
        self.t = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.model = AutoModelForTokenClassification.from_pretrained(
            folder, local_files_only=True, attn_implementation="sdpa", reference_compile=False
        ).eval()

    @torch.inference_mode()
    def __call__(self, premise, answer):
        x = self.t(
            premise,
            answer,
            add_special_tokens=True,
            return_offsets_mapping=True,
            return_tensors="pt",
            truncation="only_first",
            max_length=4096,
        )
        total = x.input_ids.shape[1]
        answer_mask = np.array([v == 1 for v in x.sequence_ids(0)])
        offsets = x.pop("offset_mapping")[0].numpy()[answer_mask, :]
        logits = self.model(**x.to(self.model.device)).logits[0].float().cpu()
        risk = logits.softmax(-1).numpy()[answer_mask, 1]
        return offsets, risk, total


def extract_source(x, model):
    rows = []
    pr = prompt(x)
    for ans in x["answers"]:
        offsets, p, total = model(pr, ans["text"])
        for i, (a, b, _, _, _) in enumerate(ans["spans"]):
            use = (offsets[:, 0] < b) & (a < offsets[:, 1])
            z = p[use]
            if not len(z):
                raise ValueError(f"{ans['id']}:{i}, no answer tokens")
            at = int(z.argmax())
            u, v = map(int, offsets[use, :][at])
            rows.append(
                dict(
                    uid=f"{ans['id']}:{i}",
                    tiny_max=float(z.max()),
                    tiny_top3=float(np.sort(z)[-3:].mean()),
                    tiny_mean=float(z.mean()),
                    tiny_a=u,
                    tiny_b=v,
                    tiny_input=total,
                )
            )
    return rows
