"""Training dua tahap (head saja → full fine-tuning) dengan pemilihan checkpoint berdasarkan val loss."""
from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from .models import get_head_params

HISTORY_COLUMNS = ["epoch", "stage", "train_loss", "train_acc", "val_loss", "val_acc", "val_f1", "lr"]


@dataclass
class TrainConfig:
    stage1_epochs: int = 5
    stage1_lr: float = 1e-3
    stage1_wd: float = 1e-2
    stage2_epochs: int = 35
    stage2_lr: float = 3e-5
    stage2_wd: float = 0.05
    eta_min: float = 1e-6
    patience: int = 10
    batch_size: int = 16
    label_smoothing: float = 0.1
    num_workers: int = 2


@dataclass
class TrainResult:
    history: pd.DataFrame
    best_state: dict
    best_epoch: int
    best_val_loss: float
    seconds: float


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _amp(device: torch.device) -> bool:
    return device.type == "cuda"


def train_one_epoch(model, loader, optimizer, criterion, scaler, device):
    model.train()
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, enabled=_amp(device)):
            out = model(x)
            loss = criterion(out, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loss_sum += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += x.size(0)
    return loss_sum / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """(val_loss, acc, macro_f1, y_true, y_pred)."""
    model.eval()
    loss_sum, ys, ps = 0.0, [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.amp.autocast(device.type, enabled=_amp(device)):
            out = model(x)
            loss = criterion(out.float(), y)
        loss_sum += loss.item() * x.size(0)
        ys.append(y.cpu().numpy())
        ps.append(out.argmax(1).cpu().numpy())
    y_true, y_pred = np.concatenate(ys), np.concatenate(ps)
    acc = float((y_true == y_pred).mean())
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return loss_sum / len(y_true), acc, f1, y_true, y_pred


def train_two_stage(model, train_loader, val_loader, cfg: TrainConfig, device) -> TrainResult:
    """Tahap 1: backbone beku, latih head. Tahap 2: semua parameter, cosine LR, early stopping (val loss).

    Checkpoint terbaik = val loss terendah di seluruh epoch (tahap 1 dan 2); model dikembalikan ke bobot itu.
    """
    start = time.time()
    model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    scaler = torch.amp.GradScaler(device.type, enabled=_amp(device))
    rows, best = [], {"loss": float("inf"), "epoch": 0, "state": None}
    epoch = 0

    def run_epoch(stage, optimizer):
        nonlocal epoch
        epoch += 1
        lr = optimizer.param_groups[0]["lr"]
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, scaler, device)
        val_loss, val_acc, val_f1 = evaluate(model, val_loader, criterion, device)[:3]
        rows.append([epoch, stage, tr_loss, tr_acc, val_loss, val_acc, val_f1, lr])
        improved = val_loss < best["loss"]
        if improved:
            best.update(loss=val_loss, epoch=epoch,
                        state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        return improved

    # Tahap 1: hanya head
    for p in model.parameters():
        p.requires_grad = False
    head = list(get_head_params(model))
    for p in head:
        p.requires_grad = True
    opt1 = torch.optim.AdamW(head, lr=cfg.stage1_lr, weight_decay=cfg.stage1_wd)
    for _ in range(cfg.stage1_epochs):
        run_epoch(1, opt1)

    # Tahap 2: semua parameter
    if cfg.stage2_epochs > 0:
        for p in model.parameters():
            p.requires_grad = True
        opt2 = torch.optim.AdamW(model.parameters(), lr=cfg.stage2_lr, weight_decay=cfg.stage2_wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=cfg.stage2_epochs, eta_min=cfg.eta_min)
        stale = 0
        for _ in range(cfg.stage2_epochs):
            improved = run_epoch(2, opt2)
            sched.step()
            stale = 0 if improved else stale + 1
            if stale >= cfg.patience:
                break

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    history = pd.DataFrame(rows, columns=HISTORY_COLUMNS)
    return TrainResult(history, best["state"], best["epoch"], best["loss"], time.time() - start)


@torch.no_grad()
def predict(model, loader, device):
    """(y_true, y_pred, probs[n, n_kelas])."""
    model.to(device).eval()
    ys, probs = [], []
    for x, y in loader:
        with torch.amp.autocast(device.type, enabled=_amp(device)):
            out = model(x.to(device))
        probs.append(torch.softmax(out.float(), 1).cpu().numpy())
        ys.append(np.asarray(y))
    probs = np.concatenate(probs)
    return np.concatenate(ys), probs.argmax(1), probs
