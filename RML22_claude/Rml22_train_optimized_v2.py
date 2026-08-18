from __future__ import annotations

import os

# Select the visible GPU before importing PyTorch.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

from pathlib import Path
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

from CNNArchitecture import CNNArchitecture
from TrainHelper_optimized import train_model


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
    "Modulationtypes": list(LABEL_DICT),
    "NumClasses": len(LABEL_DICT),
    "datatype": "RML22",
    "NumFrames": 2000,
}

TRAIN_PARAMS = {
    "num_epochs": 200,
    "n_epochs_earlystop": 16,
    "test_bactchsize": 2048,
    "LRScheduler_stepsize": 8,
    "LRSchedulerGamma": 0.1,
    "weight_decay": 5e-4,
    "optimizer_type": "Adam",
    "validation_size": 0.2,
    "clip": 5.0,
    "criterion": nn.CrossEntropyLoss(),
    "computing_device": torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    ),
    "initialize_type": "Xavier",
    "L": 128,
    "BS": int(os.getenv("RML22_BATCH_SIZE", "256")),
    "LR": 1e-3,
    "use_amp": True,
    "num_workers": int(os.getenv("RML22_NUM_WORKERS", "4")),
    "persistent_workers": True,
}

DATA_FILE = Path(os.getenv("RML22_DATA_FILE", "RML22.pkl"))
OUTPUT_DIR = Path(os.getenv("RML22_OUTPUT_DIR", "."))
RANDOM_STATE = 1


def load_dataset(data_file: Path, sequence_length: int):
    with data_file.open("rb") as handle:
        dataset = pickle.load(handle, encoding="latin1")

    selected_mods = set(DATASET_PARAMS["Modulationtypes"])
    selected_snrs = set(DATASET_PARAMS["SNRrange"].tolist())
    num_frames = DATASET_PARAMS["NumFrames"]

    data_parts = []
    label_parts = []

    # Iterate only through keys that actually exist in the dictionary.
    for (mod, snr), samples in dataset.items():
        if mod not in selected_mods or snr not in selected_snrs:
            continue

        selected = np.asarray(samples[:num_frames, :, :sequence_length])
        if selected.size == 0:
            continue

        data_parts.append(selected)
        label_parts.append(
            np.full(selected.shape[0], LABEL_DICT[mod], dtype=np.int64)
        )

    del dataset

    if not data_parts:
        raise RuntimeError("No matching modulation/SNR samples were found.")

    # vstack/concatenate happens once instead of constructing tuple labels in Python.
    data = np.ascontiguousarray(np.concatenate(data_parts, axis=0), dtype=np.float32)
    labels = np.concatenate(label_parts, axis=0)
    return data, labels


def make_sets(data: np.ndarray, labels: np.ndarray):
    x_train, x_val, y_train, y_val = train_test_split(
        data,
        labels,
        test_size=TRAIN_PARAMS["validation_size"],
        random_state=RANDOM_STATE,
        stratify=labels,
        shuffle=True,
    )

    train_set = {
        "data": torch.from_numpy(np.ascontiguousarray(x_train)),
        "labels": torch.from_numpy(np.ascontiguousarray(y_train)),
    }
    val_set = {
        "data": torch.from_numpy(np.ascontiguousarray(x_val)),
        "labels": torch.from_numpy(np.ascontiguousarray(y_val)),
    }
    return train_set, val_set


def save_plots(loss, accuracy, output_dir: Path, stem: str):
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = np.arange(1, len(loss["train"]) + 1)

    fig = plt.figure()
    plt.plot(epochs, loss["train"], label="Training")
    plt.plot(epochs, loss["valid"], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    fig.savefig(output_dir / f"{stem}_model_loss.png", dpi=150)
    plt.close(fig)

    fig = plt.figure()
    plt.plot(epochs, accuracy["train"], label="Training")
    plt.plot(epochs, accuracy["valid"], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    fig.savefig(output_dir / f"{stem}_model_acc.png", dpi=150)
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading {DATA_FILE} ...")
    data, labels = load_dataset(DATA_FILE, TRAIN_PARAMS["L"])
    print(
        f"Loaded {data.shape[0]:,} samples with shape {tuple(data.shape[1:])}; "
        f"device={TRAIN_PARAMS['computing_device']}, batch={TRAIN_PARAMS['BS']}."
    )

    train_set, val_set = make_sets(data, labels)
    del data, labels

    model = CNNArchitecture(DATASET_PARAMS["NumClasses"])
    model_file = OUTPUT_DIR / f"{DATASET_PARAMS['datatype']}_model.pt"

    _, loss, accuracy = train_model(
        model,
        str(model_file),
        train_set,
        val_set,
        TRAIN_PARAMS,
    )
    save_plots(loss, accuracy, OUTPUT_DIR, DATASET_PARAMS["datatype"])


if __name__ == "__main__":
    main()
