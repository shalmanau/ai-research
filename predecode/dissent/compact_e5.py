"""Reproduce the two-direction E5 intervention on a local FP32 BertModel.

Inference only. Call replace_last_ffn(model.eval()) on a fresh instance.
The patch is in memory. Loading the resulting state dict into a stock
BertModel would not restore this custom layer. Keep the original checkpoint.
"""
import numpy as np
import torch
from torch import nn


class SubtractPlane(nn.Module):
    """Output projection of a rank-2 negative residual update, then LayerNorm."""
    def __init__(self, layer_norm: nn.LayerNorm, plane: torch.Tensor):
        super().__init__()
        self.LayerNorm = layer_norm
        self.register_buffer("plane", plane)

    def forward(self, hidden_states, input_tensor):
        return self.LayerNorm(input_tensor - (hidden_states @ self.plane) @ self.plane.T)


def weak_plane(layer):
    """Two weakest nonconstant left directions of the frozen odd operator."""
    W1 = layer.intermediate.dense.weight.detach().double().cpu().numpy()
    W2 = layer.output.dense.weight.detach().double().cpu().numpy()
    gains = layer.attention.output.LayerNorm.weight.detach().double().cpu().numpy()
    d = len(gains)
    C = np.linalg.qr(np.ones((d, 1)), mode="complete")[0][:, 1:]
    J = ((C.T + .5 * (C.T @ W2) @ W1) * gains) @ C
    # SVD of J is independent of the experiment's eigendecomposition of J @ J.T.
    U, _, _ = np.linalg.svd(J, full_matrices=False)
    return C @ U[:, -2:]


def replace_last_ffn(model):
    """Update an unmodified, eval-mode multilingual-e5-small BertModel in place."""
    if model.training:
        raise ValueError("This is an inference intervention. First call model.eval().")
    c = model.config
    if (c.model_type, c.hidden_size, c.intermediate_size, c.num_hidden_layers,
        c.vocab_size, c.hidden_act) != ("bert", 384, 1536, 12, 250037, "gelu"):
        raise ValueError("Expected intfloat/multilingual-e5-small architecture")
    block = model.encoder.layer[-1]
    if not hasattr(block.intermediate, "dense"):
        raise ValueError("The final FFN has already been replaced or is nonstandard")
    w = block.intermediate.dense.weight
    if w.dtype != torch.float32:
        raise ValueError("Compute this replacement from the original FP32 weights")
    V = torch.as_tensor(weak_plane(block), dtype=w.dtype, device=w.device).contiguous()
    block.intermediate = nn.Identity()
    block.output = SubtractPlane(block.output.LayerNorm, V)
    return model.eval()
