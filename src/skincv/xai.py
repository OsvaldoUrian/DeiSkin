"""Explainability untuk DeiT-Tiny: Attention Rollout (Abnar & Zuidema, 2020) dan Grad-CAM untuk ViT."""
from __future__ import annotations

import numpy as np
import torch

GRID = 14  # 224 / 16


def _blocks(model):
    return model.backbone.blocks


@torch.no_grad()
def attention_rollout(model, x: torch.Tensor, discard_ratio: float = 0.0) -> np.ndarray:
    """Peta relevansi token CLS → patch (B, 14, 14), dinormalisasi berjumlah 1 per citra."""
    model.eval()
    attns, handles, fused = [], [], []
    for blk in _blocks(model):
        fused.append(blk.attn.fused_attn)
        blk.attn.fused_attn = False  # jalur eksplisit agar matriks attention bisa ditangkap
        handles.append(blk.attn.attn_drop.register_forward_hook(lambda m, inp, out: attns.append(out.detach())))
    try:
        model(x)
    finally:
        for h in handles:
            h.remove()
        for blk, f in zip(_blocks(model), fused):
            blk.attn.fused_attn = f
    B, _, N, _ = attns[0].shape
    joint = torch.eye(N).expand(B, N, N).clone()
    for a in attns:
        a = a.mean(1)  # rata-rata head
        if discard_ratio > 0:
            flat = a.view(B, -1)
            k = int(flat.shape[1] * discard_ratio)
            idx = flat.topk(k, dim=1, largest=False).indices
            flat.scatter_(1, idx, 0)
        a = a + torch.eye(N)
        a = a / a.sum(-1, keepdim=True)
        joint = a @ joint
    m = joint[:, 0, 1:].reshape(B, GRID, GRID).clamp(min=0)
    m = m / m.sum((1, 2), keepdim=True)
    return m.numpy()


def gradcam_vit(model, x: torch.Tensor, target: torch.Tensor | None = None):
    """Grad-CAM pada token keluaran norm1 blok terakhir. Return (maps (B,14,14) normalisasi, prediksi (B,))."""
    model.eval()
    store = {}
    layer = _blocks(model)[-1].norm1
    h1 = layer.register_forward_hook(lambda m, i, o: store.__setitem__("act", o))
    try:
        x = x.clone().requires_grad_(True)
        logits = model(x)
        preds = logits.argmax(1)
        tgt = preds if target is None else target
        act = store["act"]
        grads = torch.autograd.grad(logits.gather(1, tgt[:, None]).sum(), act)[0]
    finally:
        h1.remove()
    act, grads = act[:, 1:, :].detach(), grads[:, 1:, :]          # buang token CLS
    weights = grads.mean(1, keepdim=True)                          # (B,1,C)
    cam = torch.relu((weights * act).sum(-1)).reshape(-1, GRID, GRID)
    s = cam.sum((1, 2), keepdim=True)
    cam = torch.where(s > 0, cam / s.clamp(min=1e-12), cam)
    return cam.numpy(), preds.detach().numpy()


def border_share(m: np.ndarray, width: int = 2) -> float:
    """Proporsi relevansi pada pita tepi selebar `width` patch (area seragam = 96/196 untuk width=2)."""
    inner = m[width:-width, width:-width].sum()
    total = m.sum()
    return float((total - inner) / total) if total > 0 else 0.0
