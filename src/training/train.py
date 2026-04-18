"""Training loop with early stopping, LR scheduling, and checkpointing."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm


@dataclass
class EpochStats:
    epoch: int
    train_loss: float
    train_acc: float
    val_loss: float
    val_acc: float
    lr: float
    time_s: float


@dataclass
class TrainingHistory:
    epochs: list[EpochStats] = field(default_factory=list)

    def to_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = [asdict(e) for e in self.epochs]
        with path.open("w") as f:
            json.dump(data, f, indent=2)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    grad_clip: float | None = None,
    desc: str = "",
) -> tuple[float, float]:
    """Single epoch of train (optimizer provided) or eval (None)."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    correct = 0
    total = 0
    pbar = tqdm(loader, desc=desc, leave=False)
    for feats, labels, _meta in pbar:
        feats = feats.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.set_grad_enabled(is_train):
            logits = model(feats)
            loss = criterion(logits, labels)

        if is_train:
            optimizer.zero_grad()
            loss.backward()
            if grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        total_loss += loss.item() * feats.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += feats.size(0)
        pbar.set_postfix(loss=f"{total_loss/total:.4f}", acc=f"{correct/total:.3f}")

    avg_loss = total_loss / total
    acc = correct / total
    return avg_loss, acc


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    num_epochs: int = 50,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-5,
    scheduler_factor: float = 0.5,
    scheduler_patience: int = 5,
    early_stopping_patience: int = 10,
    grad_clip: float | None = 1.0,
    checkpoint_dir: str | Path = "results/checkpoints",
    log_dir: str | Path = "results/logs",
) -> TrainingHistory:
    """Full training loop. Saves best and last checkpoints."""
    checkpoint_dir = Path(checkpoint_dir); checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(log_dir); log_dir.mkdir(parents=True, exist_ok=True)

    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=scheduler_factor,
        patience=scheduler_patience,
    )

    history = TrainingHistory()
    best_val_loss = float("inf")
    epochs_without_improvement = 0

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(
            model, train_loader, criterion, device,
            optimizer=optimizer, grad_clip=grad_clip,
            desc=f"Epoch {epoch}/{num_epochs} [train]",
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, device, desc=f"Epoch {epoch}/{num_epochs} [val]  ",
        )
        scheduler.step(val_loss)
        lr_now = optimizer.param_groups[0]["lr"]

        stats = EpochStats(
            epoch=epoch, train_loss=tr_loss, train_acc=tr_acc,
            val_loss=val_loss, val_acc=val_acc, lr=lr_now,
            time_s=time.time() - t0,
        )
        history.epochs.append(stats)
        print(
            f"[{epoch:3d}] train loss={tr_loss:.4f} acc={tr_acc:.3f} | "
            f"val loss={val_loss:.4f} acc={val_acc:.3f} | lr={lr_now:.2e} "
            f"| {stats.time_s:.1f}s"
        )

        # save last
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "val_loss": val_loss,
            "val_acc": val_acc,
        }, checkpoint_dir / "last.pt")

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "val_loss": val_loss,
                "val_acc": val_acc,
            }, checkpoint_dir / "best.pt")
            print(f"    ↳ new best val_loss={best_val_loss:.4f} (saved best.pt)")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= early_stopping_patience:
                print(f"Early stopping at epoch {epoch} "
                      f"(no val improvement for {early_stopping_patience} epochs).")
                break

        # incremental log
        history.to_json(log_dir / "history.json")

    history.to_json(log_dir / "history.json")
    return history
