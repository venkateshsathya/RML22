#!/usr/bin/env python3
"""Efficient RML22 CNN training script.

Compatible with the existing CNNArchitecture.py and TrainHelper.py interface.
"""

import os

# Set the visible GPU before importing PyTorch.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

import gc
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

from CNNArchitecture import CNNArchitecture
from TrainHelper import train_model


# -----------------------------------------------------------------------------
# Reproducibility and CUDA performance
# -----------------------------------------------------------------------------
SEED = 1
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
DATA_FILE = Path("RML22.pkl")
OUTPUT_DIR = Path(".")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

L = 128
BS_RANGE = [int(os.environ.get("RML22_BATCH_SIZE", "256"))]
LR = 1e-3
INITIALIZE_TYPE = "Xavier"

LABEL_DICT = {
    "QAM16": 0,
    "QAM64": 1,
    "8PSK": 2,
    "WBFM": 3,
    "BPSK": 4,
    "CPFSK": 5,
    "AM-DSB": 6,
    "GFSK": 7,
    "PAM4": 8,
    "QPSK": 9,
}

DATASET_PARAMS = {
    "SNRrange": np.arange(-20, 21, 2),
    "Modulationtypes": [
        "QAM16", "QAM64", "8PSK", "WBFM", "BPSK",
        "CPFSK", "AM-DSB", "GFSK", "PAM4", "QPSK",
    ],
    "datatype": "RML22",
    "NumFrames": 2000,
}
DATASET_PARAMS["NumClasses"] = len(DATASET_PARAMS["Modulationtypes"])


# -----------------------------------------------------------------------------
# Dataset loading
# -----------------------------------------------------------------------------
def load_dataset(data_file: Path, frame_length: int):
    """Load only requested modulation/SNR subsets and create compact arrays."""
    with data_file.open("rb") as file:
        dataset = pickle.load(file, encoding="latin1")

    selected_mods = set(DATASET_PARAMS["Modulationtypes"])
    selected_snrs = set(int(v) for v in DATASET_PARAMS["SNRrange"])
    num_frames = DATASET_PARAMS["NumFrames"]

    data_parts = []
    label_parts = []

    # Sorting keeps dataset construction deterministic.
    for mod, snr in sorted(dataset.keys(), key=lambda item: (item[0], item[1])):
        if mod not in selected_mods or int(snr) not in selected_snrs:
            continue

        samples = np.asarray(dataset[(mod, snr)])[:num_frames, :, :frame_length]
        samples = np.ascontiguousarray(samples, dtype=np.float32)

        data_parts.append(samples)
        label_parts.append(
            np.full(samples.shape[0], LABEL_DICT[mod], dtype=np.int64)
        )

    del dataset
    gc.collect()

    if not data_parts:
        raise RuntimeError(f"No matching samples were found in {data_file}")

    data = np.concatenate(data_parts, axis=0)
    labels = np.concatenate(label_parts, axis=0)

    del data_parts, label_parts
    gc.collect()

    print(f"Dataset loaded: data={data.shape}, labels={labels.shape}")
    print(f"Data memory: {data.nbytes / 1024**3:.2f} GiB")
    return data, labels


def make_train_validation_sets(data: np.ndarray, labels: np.ndarray, validation_size: float):
    """Create one stratified split; the original script created an unused test set."""
    train_idx, val_idx = train_test_split(
        np.arange(labels.shape[0]),
        test_size=validation_size,
        random_state=SEED,
        shuffle=True,
        stratify=labels,
    )

    # Advanced indexing creates exactly the two arrays needed by TrainHelper.
    x_train = np.ascontiguousarray(data[train_idx], dtype=np.float32)
    x_val = np.ascontiguousarray(data[val_idx], dtype=np.float32)
    y_train = np.ascontiguousarray(labels[train_idx], dtype=np.int64)
    y_val = np.ascontiguousarray(labels[val_idx], dtype=np.int64)

    del data, labels, train_idx, val_idx
    gc.collect()

    # from_numpy avoids the additional copy made by torch.tensor(...).
    train_set = {
        "data": torch.from_numpy(x_train),
        "labels": torch.from_numpy(y_train),
    }
    val_set = {
        "data": torch.from_numpy(x_val),
        "labels": torch.from_numpy(y_val),
    }

    print(f"Training samples:   {len(y_train):,}")
    print(f"Validation samples: {len(y_val):,}")
    return train_set, val_set


def save_training_plots(loss, accuracy, output_prefix: Path):
    epochs = np.arange(len(loss["train"]))

    fig = plt.figure()
    plt.plot(epochs, loss["train"], label="Training")
    plt.plot(epochs, loss["valid"], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    fig.savefig(f"{output_prefix}_model_loss.png", dpi=150)
    plt.close(fig)

    fig = plt.figure()
    plt.plot(epochs, accuracy["train"], label="Training")
    plt.plot(epochs, accuracy["valid"], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    fig.savefig(f"{output_prefix}_model_acc.png", dpi=150)
    plt.close(fig)


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset file not found: {DATA_FILE.resolve()}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Computing device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    data, labels = load_dataset(DATA_FILE, L)

    # Build the split once. The original code rebuilt it for every batch size.
    train_set, val_set = make_train_validation_sets(data, labels, validation_size=0.2)

    for batch_size in BS_RANGE:
        train_params = {
            "num_epochs": 200,
            "n_epochs_earlystop": 16,
            "test_bactchsize": 1024,  # Retained for TrainHelper compatibility.
            "LRScheduler_stepsize": 8,
            "LRSchedulerGamma": 0.1,
            "weight_decay": 5e-4,
            "optimizer_type": "Adam",
            "validation_size": 0.2,
            "clip": 5,
            "criterion": nn.CrossEntropyLoss(),
            "computing_device": device,
            "initialize_type": INITIALIZE_TYPE,
            "L": L,
            "BS": batch_size,
            "LR": LR,
            # TrainHelper may use these optional acceleration settings.
            "pin_memory": device.type == "cuda",
            "num_workers": min(8, os.cpu_count() or 1),
            "persistent_workers": True,
            "amp": device.type == "cuda",
        }

        output_prefix = OUTPUT_DIR / f"{DATASET_PARAMS['datatype']}_bs{batch_size}"
        model_file = f"{output_prefix}_model.pt"

        model = CNNArchitecture(DATASET_PARAMS["NumClasses"])
        _, loss, accuracy = train_model(
            model,
            model_file,
            train_set,
            val_set,
            train_params,
        )
        save_training_plots(loss, accuracy, output_prefix)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
