## Training script for CNNArchitecture on RML22 dataset
# Produces: LRScheduled_0.001_BS_128XavierAdam_L_128_dataIs_RML2022All.01A_model.pt
# Usage: python train_RML22.py

import sys
sys.path.insert(1, '/home/kskim/workspace2/AMR-Benchmark/RML22/ModulationClassification/ModelClassDefinitions/')
sys.path.insert(1, '/home/kskim/workspace2/AMR-Benchmark/RML22/ModulationClassification/Mainfiles_Sep2020/')
sys.path.insert(1, '/home/kskim/workspace2/AMR-Benchmark/RML22/ModulationClassification/')

import numpy as np
import pickle
import datetime
import torch
import torch.nn as nn
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from CNNArchitecture import CNNArchitecture
from TrainHelper import train_model

import warnings
warnings.filterwarnings('ignore')

##################################################
# Parameters
##################################################

# ── dataset ──
#DATASET_PATH = '/media/database/kskim_db/AMR-Benchmark/RML22/RML22_code/RML22.pkl'
DATASET_PATH = '/media/database/kskim_db/AMR-Benchmark/RML22/RML22_code/RML22_n2.pkl'
FRAME_LENGTH = 128       # number of IQ samples per frame (must match CNN fc1 input)
                         # CNNArchitecture: 2ch × 128 → conv → pool×3 → 32×(128/8)=512 → fc1(512,128)

# ── label map — must match evaluation code ──
label_dict = {
    'BPSK'  : 0,
    'QPSK'  : 1,
    '8PSK'  : 2,
    'QAM16' : 3,
    'QAM32' : 4,
    'QAM64' : 5,
    'QAM128': 6,
    'QAM256': 7,
    'PAM4'  : 8,
    'PAM8'  : 9,
    'PAM16' : 10,
    'PAM32' : 11,
    'PAM64' : 12,
    '16PSK' : 13,
    '32PSK' : 14,
    '64PSK' : 15,
    '16APSK': 16,
    '32APSK': 17,
    '2FSK'  : 18,
    '4FSK'  : 19,
    '4ASK'  : 20,
    '8ASK'  : 21,
    'GFSK'  : 22,
    'CPFSK' : 23,
    'WBFM'  : 24,
    'AM-DSB': 25,
    'AM-SSB': 26,
}

# ── training params ──
TrainParams = {
    'num_epochs'          : 100,
    'BS'                  : 128,
    'LR'                  : 0.001,
    'criterion'           : nn.CrossEntropyLoss(),
    'optimizer_type'      : 'Adam',
    'weight_decay'        : 0,
    'LRScheduler_stepsize': 10,
    'LRSchedulerGamma'    : 0.5,
    'n_epochs_earlystop'  : 10,
    'clip'                : 5,
    'test_bactchsize'     : 256,
    'computing_device'    : torch.device("cuda" if torch.cuda.is_available() else "cpu"),
}

# ── model save path (must match evaluation code) ──
MODEL_DIR  = '/home/kskim/workspace2/AMR-Benchmark/RML22/ModulationClassification/'
MODEL_NAME = 'LRScheduled_0.001_BS_128XavierAdam_L_128_dataIs_RML2022All.01A_model.pt'
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_NAME)
os.makedirs(MODEL_DIR, exist_ok=True)

##################################################
# Load dataset
##################################################
print(f"Loading dataset: {DATASET_PATH}")
with open(DATASET_PATH, 'rb') as f:
    dataset = pickle.load(f)

snrs = sorted(list(set(k[1] for k in dataset.keys())))
mods = sorted(list(set(k[0] for k in dataset.keys())))
print(f"Modulations : {mods}")
print(f"SNR range   : {snrs}")
print(f"Total keys  : {len(dataset)}")

# ── filter to only mods in label_dict ──
mods_valid = [m for m in mods if m in label_dict]
mods_skip  = [m for m in mods if m not in label_dict]
if mods_skip:
    print(f"WARNING: skipping mods not in label_dict: {mods_skip}")

##################################################
# Build X, y arrays
##################################################
print("\nBuilding X, y arrays...")
X_list, y_list = [], []

for mod in mods_valid:
    for snr in snrs:
        if (mod, snr) not in dataset:
            continue
        data = dataset[(mod, snr)]           # shape: (N, 2, frame_len)
        N    = data.shape[0]
        # slice to FRAME_LENGTH
        x    = data[:, :, 0:FRAME_LENGTH].astype(np.float32)
        y    = np.full(N, label_dict[mod], dtype=np.int64)
        X_list.append(x)
        y_list.append(y)

X = np.vstack(X_list)   # (total_samples, 2, FRAME_LENGTH)
y = np.concatenate(y_list)

print(f"X shape     : {X.shape}")
print(f"y shape     : {y.shape}")
print(f"Num classes : {len(mods_valid)}")
print(f"Class dist  : {dict(zip(*np.unique(y, return_counts=True)))}")

##################################################
# Train / val split
##################################################
x_train, x_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nx_train : {x_train.shape}  y_train: {y_train.shape}")
print(f"x_val   : {x_val.shape}  y_val  : {y_val.shape}")

train_set = {
    'data'  : torch.tensor(x_train).float(),
    'labels': torch.tensor(y_train).long(),
}
val_set = {
    'data'  : torch.tensor(x_val).float(),
    'labels': torch.tensor(y_val).long(),
}

##################################################
# Model
##################################################
num_classes = len(mods_valid)
print(f"\nBuilding CNNArchitecture with {num_classes} classes")
print(f"Device: {TrainParams['computing_device']}")

# ── verify fc1 input size matches frame length ──
# CNNArchitecture: 3 × (conv + BN + relu + maxpool2)
# input: (B, 2, L) → pool×3 → (B, 32, L//8)
# fc1 expects: 32 × (L//8) = 512  →  L must be 128
assert FRAME_LENGTH == 128, \
    f"CNNArchitecture fc1 expects input 512 = 32×16 (L=128), got L={FRAME_LENGTH}"

model = CNNArchitecture(num_classes=num_classes, activation='relu')
TrainParams['criterion'] = nn.CrossEntropyLoss()

##################################################
# Train
##################################################
print(f"\nStarting training → {MODEL_PATH}")
print(f"Epochs       : {TrainParams['num_epochs']}")
print(f"Batch size   : {TrainParams['BS']}")
print(f"LR           : {TrainParams['LR']}")
print(f"Early stop   : {TrainParams['n_epochs_earlystop']} epochs")
print(f"LR scheduler : step={TrainParams['LRScheduler_stepsize']}, γ={TrainParams['LRSchedulerGamma']}")
print(f"Started at   : {datetime.datetime.now()}\n")

model, Loss, Accuracy = train_model(
    model      = model,
    model_file = MODEL_PATH,
    train_set  = train_set,
    val_set    = val_set,
    TrainParams= TrainParams,
)

print(f"\nTraining complete at {datetime.datetime.now()}")
print(f"Model saved : {MODEL_PATH}")

##################################################
# Plot training curves
##################################################
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("CNNArchitecture training on RML22", fontsize=13)

axes[0].plot(Loss['train'],  label='Train loss',  color='steelblue')
axes[0].plot(Loss['valid'],  label='Val loss',    color='darkorange')
axes[0].set_title("Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()
axes[0].grid(True, alpha=0.4)

axes[1].plot(Accuracy['train'], label='Train acc',  color='steelblue')
axes[1].plot(Accuracy['valid'], label='Val acc',    color='darkorange')
axes[1].set_title("Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].legend()
axes[1].grid(True, alpha=0.4)

plt.tight_layout()
curve_path = MODEL_PATH.replace('.pt', '_curves.png')
plt.savefig(curve_path, dpi=150)
plt.show()
print(f"Curves saved: {curve_path}")

##################################################
# Quick validation accuracy report
##################################################
print("\n── Final validation accuracy per SNR ──")
model.eval()
device = TrainParams['computing_device']

for snr in snrs:
    X_snr, y_snr = [], []
    for mod in mods_valid:
        if (mod, snr) not in dataset:
            continue
        data = dataset[(mod, snr)][:, :, 0:FRAME_LENGTH].astype(np.float32)
        X_snr.append(data)
        y_snr.append(np.full(data.shape[0], label_dict[mod]))
    if not X_snr:
        continue
    X_snr = torch.tensor(np.vstack(X_snr)).float().to(device)
    y_snr = np.concatenate(y_snr)

    with torch.no_grad():
        out  = model(X_snr).cpu().numpy()
        pred = np.argmax(out, axis=1)
        acc  = np.mean(pred == y_snr)
    print(f"  SNR={snr:+4d} dB  acc={acc:.4f}")
