from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, TensorDataset


def _make_loader(
    dataset: TensorDataset,
    batch_size: int,
    shuffle: bool,
    device: torch.device,
    num_workers: int,
    persistent_workers: bool,
) -> DataLoader:
    use_cuda = device.type == "cuda"
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=use_cuda,
        persistent_workers=persistent_workers and num_workers > 0,
        drop_last=False,
    )


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for data, labels in loader:
        data = data.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp and device.type == "cuda",
        ):
            outputs = model(data)
            loss = criterion(outputs, labels)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (outputs.argmax(dim=1) == labels).sum().item()
        total_samples += batch_size

    if total_samples == 0:
        return 0.0, 0.0

    return total_loss / total_samples, total_correct / total_samples


def _make_optimizer(model: nn.Module, params: Dict) -> optim.Optimizer:
    optimizer_type = params["optimizer_type"].lower()
    lr = params["LR"]
    weight_decay = params.get("weight_decay", 0.0)

    if optimizer_type == "adam":
        return optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if optimizer_type == "adamw":
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if optimizer_type == "sgd":
        return optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=params.get("momentum", 0.9),
            weight_decay=weight_decay,
        )
    if optimizer_type == "rmsprop":
        return optim.RMSprop(model.parameters(), lr=lr, weight_decay=weight_decay)

    raise ValueError(f"Unsupported optimizer_type: {params['optimizer_type']}")


def train_model(model, model_file, train_set, val_set, TrainParams):
    device = TrainParams.get(
        "computing_device",
        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")

    model = model.to(device)
    criterion = TrainParams["criterion"].to(device)
    num_epochs = int(TrainParams["num_epochs"])
    batch_size = int(TrainParams["BS"])
    eval_batch_size = int(TrainParams.get("test_bactchsize", batch_size * 4))
    patience = int(TrainParams["n_epochs_earlystop"])
    clip = float(TrainParams.get("clip", 0.0))
    num_workers = int(TrainParams.get("num_workers", 0))
    persistent_workers = bool(TrainParams.get("persistent_workers", True))
    use_amp = bool(TrainParams.get("use_amp", True)) and device.type == "cuda"

    train_data = train_set["data"].contiguous().float()
    train_labels = train_set["labels"].contiguous().long()
    val_data = val_set["data"].contiguous().float()
    val_labels = val_set["labels"].contiguous().long()

    train_dataset = TensorDataset(train_data, train_labels)
    val_dataset = TensorDataset(val_data, val_labels)

    train_loader = _make_loader(
        train_dataset, batch_size, True, device, num_workers, persistent_workers
    )
    train_eval_loader = _make_loader(
        train_dataset, eval_batch_size, False, device, num_workers, persistent_workers
    )
    val_loader = _make_loader(
        val_dataset, eval_batch_size, False, device, num_workers, persistent_workers
    )

    optimizer = _make_optimizer(model, TrainParams)
    scheduler = StepLR(
        optimizer,
        step_size=int(TrainParams["LRScheduler_stepsize"]),
        gamma=float(TrainParams["LRSchedulerGamma"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    model_path = Path(model_file)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    stem = model_path.with_suffix("")
    loss_file = Path(f"{stem}_loss.pkl")
    accuracy_file = Path(f"{stem}_accuracy.pkl")
    checkpoint_file = Path(f"{stem}_checkpoint.pt")

    Loss = {"train": [], "valid": []}
    Accuracy = {"train": [], "valid": []}
    start_epoch = 1
    best_val_loss = float("inf")
    epochs_without_improvement = 0

    if checkpoint_file.is_file():
        checkpoint = torch.load(checkpoint_file, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        if use_amp and checkpoint.get("scaler_state"):
            scaler.load_state_dict(checkpoint["scaler_state"])
        Loss = checkpoint.get("Loss", Loss)
        Accuracy = checkpoint.get("Accuracy", Accuracy)
        start_epoch = int(checkpoint["epoch"]) + 1
        best_val_loss = float(checkpoint.get("best_val_loss", best_val_loss))
        epochs_without_improvement = int(
            checkpoint.get("epochs_without_improvement", 0)
        )
        print(f"Resuming from epoch {start_epoch}.")
    elif model_path.is_file():
        model.load_state_dict(torch.load(model_path, map_location=device))
        if loss_file.is_file():
            with loss_file.open("rb") as handle:
                Loss = pickle.load(handle)
        if accuracy_file.is_file():
            with accuracy_file.open("rb") as handle:
                Accuracy = pickle.load(handle)
        start_epoch = len(Loss["train"]) + 1
        best_val_loss, _ = evaluate(model, val_loader, criterion, device, use_amp)
        print(f"Loaded legacy model; continuing from epoch {start_epoch}.")
    else:
        print(f"Starting training on {device}.")

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    last_epoch = start_epoch - 1

    for epoch in range(start_epoch, num_epochs + 1):
        last_epoch = epoch
        model.train()
        running_loss = 0.0
        running_samples = 0

        for data, labels in train_loader:
            data = data.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp,
            ):
                outputs = model(data)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            if clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.detach().item() * labels.size(0)
            running_samples += labels.size(0)

        # One evaluation pass per split computes both metrics.
        train_loss, train_acc = evaluate(
            model, train_eval_loader, criterion, device, use_amp
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device, use_amp)

        Loss["train"].append(train_loss)
        Loss["valid"].append(val_loss)
        Accuracy["train"].append(train_acc)
        Accuracy["valid"].append(val_acc)

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:03d}/{num_epochs} | LR {current_lr:.3e} | "
            f"train loss {train_loss:.6f}, acc {train_acc:.4f} | "
            f"val loss {val_loss:.6f}, acc {val_acc:.4f}"
        )

        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save(model.state_dict(), model_path)
        else:
            epochs_without_improvement += 1

        scheduler.step()

        checkpoint = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict() if use_amp else None,
            "best_val_loss": best_val_loss,
            "epochs_without_improvement": epochs_without_improvement,
            "Loss": Loss,
            "Accuracy": Accuracy,
        }
        torch.save(checkpoint, checkpoint_file)

        with loss_file.open("wb") as handle:
            pickle.dump(Loss, handle, protocol=pickle.HIGHEST_PROTOCOL)
        with accuracy_file.open("wb") as handle:
            pickle.dump(Accuracy, handle, protocol=pickle.HIGHEST_PROTOCOL)

        if epochs_without_improvement >= patience:
            print(f"Early stopping after {epoch} epochs.")
            break

    if model_path.is_file():
        model.load_state_dict(torch.load(model_path, map_location=device))

    print(f"Training complete after epoch {last_epoch}.")
    return model, Loss, Accuracy
