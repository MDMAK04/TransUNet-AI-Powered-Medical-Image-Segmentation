# Export of notebook code for Kaggle; install dependencies before running.
from IPython.display import display


# %% [markdown]
# # TransUNet: Medical Image Segmentation on Synapse
# 
# Reproduction de l'architecture TransUNet proposée par
# Chen et al. (2021).
# 
# ## Objective
# 
# Entraîner TransUNet sur le dataset Synapse en utilisant
# le code source officiel et les poids pré-entraînés
# du modèle hybride R50+ViT-B/16 sur ImageNet-21k.
# 
# ## Training Strategy
# 
# - Transfer Learning
# - Full Fine-tuning
# - Multi-GPU Training (2 Tesla T4)
# - Automatic Mixed Precision (AMP)
# - Checkpoint and Resume Training
# 
# ## References
# 
# - Paper: https://arxiv.org/abs/2102.04306v1
# - Official code: https://github.com/Beckschen/TransUNet
# - Pretrained backbone: Google Vision Transformer

# %% [markdown]
# > Repository reconstruction: based on the pre-training notebook shared before the final Kaggle run, with the DataParallel resume fix applied. The original training logs and final executed notebook should be downloaded from Kaggle for archival use.

# %% [markdown]
# ## 1. Environment Setup
# 
# Installation des dépendances nécessaires et importation
# des bibliothèques utilisées pour entraîner TransUNet.
# 
# Nous utilisons PyTorch avec CUDA et deux GPU Tesla T4.

# %%
# %pip install -q ml-collections medpy SimpleITK tensorboardX

# %%
import os
import sys
import copy
import random
import shutil
import time
import json

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from tqdm.auto import tqdm

DEVICE = torch.device("cuda:0")
NUM_GPUS = 2

assert torch.cuda.device_count() >= NUM_GPUS

print("PyTorch :", torch.__version__)
print("CUDA :", torch.version.cuda)

for i in range(NUM_GPUS):
    print(f"GPU {i} :", torch.cuda.get_device_name(i))

# %% [markdown]
# ## 2. Dataset and Project Paths
# 
# Configuration des chemins du dataset Synapse, du code
# source officiel et des poids pré-entraînés.
# 
# Les données sont conservées dans /kaggle/input.
# Le code source est copié dans un espace modifiable.
# Les checkpoints sont enregistrés dans /kaggle/working.

# %%
SOURCE = Path(
    "/kaggle/input/datasets/mohammedelmakhloufi/"
    "transunet-synapse/project_TransUNet"
)

CODE = SOURCE / "TransUNet"
DATA = SOURCE / "data/Synapse"

TRAIN = DATA / "train_npz"
TEST = DATA / "test_vol_h5"

WEIGHTS = (
    SOURCE /
    "model/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz"
)

# Local source code
CODE_LOCAL = Path("/kaggle/temp/TransUNet")

shutil.copytree(
    CODE,
    CODE_LOCAL,
    dirs_exist_ok=True
)

LIST_DIR = CODE_LOCAL / "lists/lists_Synapse"

# Output directory
OUTPUT = Path("/kaggle/working/TransUNet_results")
OUTPUT.mkdir(parents=True, exist_ok=True)

assert TRAIN.is_dir()
assert TEST.is_dir()
assert WEIGHTS.is_file()
assert LIST_DIR.is_dir()

print("Training slices :", len(list(TRAIN.glob("*.npz"))))
print("Test volumes :", len(list(TEST.glob("*.h5"))))
print("Pretrained weights :", WEIGHTS.exists())
print("Output directory :", OUTPUT)

# %% [markdown]
# ## 3. Import Official TransUNet Components
# 
# Réutilisation de l'implémentation officielle de TransUNet.
# 
# Nous importons l'architecture, les configurations,
# le dataset, les transformations et la Dice Loss
# directement depuis les fichiers des auteurs.

# %%
sys.path.insert(0, str(CODE_LOCAL / "datasets"))
sys.path.insert(0, str(CODE_LOCAL))

from networks.vit_seg_modeling import VisionTransformer
from networks.vit_seg_modeling import CONFIGS

from dataset_synapse import Synapse_dataset
from dataset_synapse import RandomGenerator

from utils import DiceLoss

print("Official TransUNet components imported!")

# %% [markdown]
# ## 4. Experimental Configuration
# 
# Configuration de TransUNet-Base en suivant les paramètres
# expérimentaux de l'article original.
# 
# Le batch size global est fixé à 24 images, réparties
# entre deux GPU Tesla T4.
# 
# Tous les paramètres du modèle seront entraînés.

# %%
# Reproducibility
SEED = 1234

# Model configuration
MODEL_NAME = "R50-ViT-B_16"
IMG_SIZE = 224
PATCH_SIZE = 16
NUM_CLASSES = 9
N_SKIP = 3

# Training configuration
BATCH_PER_GPU = 12
BATCH_SIZE = BATCH_PER_GPU * NUM_GPUS

EPOCHS = 150
BASE_LR = 0.01
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4

# Loss configuration
CE_WEIGHT = 0.5
DICE_WEIGHT = 0.5

# GPU and DataLoader
USE_AMP = True
NUM_WORKERS = min(8, os.cpu_count() or 2)

# Maximum training duration per session
MAX_SESSION_HOURS = 10

# Reproducibility
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

print("Architecture :", MODEL_NAME)
print("Global batch size :", BATCH_SIZE)
print("Learning rate :", BASE_LR)
print("Epochs :", EPOCHS)
print("DataLoader workers :", NUM_WORKERS)

# %% [markdown]
# ## 5. Dataset and DataLoader
# 
# Préparation des 2211 coupes d'entraînement du dataset
# Synapse avec le preprocessing officiel de TransUNet.
# 
# Les images sont redimensionnées vers 224 x 224.
# Les transformations aléatoires sont appliquées aux
# images et à leurs masques correspondants.
# 
# La séparation originale des données est conservée.

# %%
train_transform = RandomGenerator(
    output_size=[IMG_SIZE, IMG_SIZE]
)

train_dataset = Synapse_dataset(
    base_dir=str(TRAIN),
    list_dir=str(LIST_DIR),
    split="train",
    transform=train_transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    drop_last=False
)

ITERATIONS_PER_EPOCH = len(train_loader)
TOTAL_ITERATIONS = EPOCHS * ITERATIONS_PER_EPOCH

print("Training samples :", len(train_dataset))
print("Batch size :", BATCH_SIZE)
print("Iterations per epoch :", ITERATIONS_PER_EPOCH)
print("Total iterations :", TOTAL_ITERATIONS)

# %% [markdown]
# ## 6. TransUNet Model Initialization
# 
# Construction de l'architecture officielle R50-ViT-B_16.
# 
# L'encodeur hybride ResNetV2 + Vision Transformer est
# initialisé avec les poids pré-entraînés sur ImageNet-21k.
# 
# Le décodeur CUP et la Segmentation Head sont nouvellement
# initialisés.
# 
# Tous les paramètres restent entraînables afin de réaliser
# un Full Fine-tuning sur Synapse.

# %%
# Official TransUNet configuration
config = copy.deepcopy(CONFIGS[MODEL_NAME])

config.n_classes = NUM_CLASSES
config.n_skip = N_SKIP

config.patches.grid = (
    IMG_SIZE // PATCH_SIZE,
    IMG_SIZE // PATCH_SIZE
)

# Build complete TransUNet
model = VisionTransformer(
    config,
    img_size=IMG_SIZE,
    num_classes=NUM_CLASSES
)

# Load pretrained hybrid encoder weights
with np.load(WEIGHTS) as pretrained_weights:
    model.load_from(pretrained_weights)

# Full fine-tuning
for param in model.parameters():
    param.requires_grad = True

# Model information
total_params = sum(
    p.numel() for p in model.parameters()
)

trainable_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("Model :", MODEL_NAME)
print("Total parameters :", f"{total_params:,}")
print("Trainable parameters :", f"{trainable_params:,}")
print("ImageNet weights loaded successfully!")

# %% [markdown]
# ## 7. Training Setup
# 
# Distribution de TransUNet sur deux GPU Tesla T4.
# 
# Utilisation de la fonction de perte originale :
# 50% Cross-Entropy et 50% Dice Loss.
# 
# L'optimisation utilise SGD avec momentum et weight decay.
# Automatic Mixed Precision est activée pour réduire
# la consommation de mémoire GPU.

# %%
import gc

# Remove existing DataParallel wrappers before recreating the optimizer.
if "checkpoint" in globals():
    del checkpoint
while isinstance(model, nn.DataParallel):
    model = model.module
gc.collect()
torch.cuda.empty_cache()

# Move model to GPU
model = model.to(DEVICE)

# Multi-GPU training
model = nn.DataParallel(
    model,
    device_ids=[0, 1]
)

# Loss functions
criterion_ce = nn.CrossEntropyLoss()
criterion_dice = DiceLoss(NUM_CLASSES)

# Optimizer
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=BASE_LR,
    momentum=MOMENTUM,
    weight_decay=WEIGHT_DECAY
)

# Mixed Precision
scaler = torch.amp.GradScaler(
    "cuda",
    enabled=USE_AMP
)

print("Multi-GPU training ready!")
print("Optimizer : SGD")
print("Loss : Cross-Entropy + Dice")
print("Mixed Precision :", USE_AMP)

# %% [markdown]
# ## 8. Checkpoint and Resume Training
# 
# Sauvegarde de l'état complet de l'entraînement après
# chaque epoch.
# 
# Le checkpoint contient les poids du modèle, l'état
# de l'optimiseur, le GradScaler, le numéro de l'epoch
# et l'historique des losses.
# 
# Cette stratégie permet de reprendre l'entraînement
# après une interruption de la session Kaggle.

# %%
CHECKPOINT = OUTPUT / "checkpoint_latest.pth"

# Pour la première session, conserver None.
# Pour une nouvelle session, indiquer le chemin
# du checkpoint sauvegardé précédemment.
RESUME_FROM = None

start_epoch = 0
global_step = 0
history = []

experiment_config = {
    "model": MODEL_NAME,
    "dataset": "Synapse",
    "img_size": IMG_SIZE,
    "patch_size": PATCH_SIZE,
    "num_classes": NUM_CLASSES,
    "n_skip": N_SKIP,
    "batch_size": BATCH_SIZE,
    "epochs": EPOCHS,
    "base_lr": BASE_LR,
    "momentum": MOMENTUM,
    "weight_decay": WEIGHT_DECAY,
    "ce_weight": CE_WEIGHT,
    "dice_weight": DICE_WEIGHT,
    "seed": SEED,
    "amp": USE_AMP,
    "total_iterations": TOTAL_ITERATIONS
}

# Save experimental configuration
with open(OUTPUT / "config.json", "w") as f:
    json.dump(experiment_config, f, indent=4)

# Select checkpoint
resume_path = (
    CHECKPOINT if CHECKPOINT.exists()
    else RESUME_FROM
)

# Resume training if checkpoint exists
if resume_path is not None:

    checkpoint = torch.load(
        resume_path,
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["config"] == experiment_config, \
        "Checkpoint configuration mismatch"

    model.module.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    scaler.load_state_dict(
        checkpoint["scaler_state_dict"]
    )

    start_epoch = checkpoint["epoch"] + 1
    global_step = checkpoint["global_step"]
    history = checkpoint["history"]

    del checkpoint

    print("Training resumed from epoch :", start_epoch + 1)

else:
    print("Starting a new training from ImageNet weights")

# %%
def save_checkpoint(epoch):

    checkpoint = {
        "epoch": epoch,
        "global_step": global_step,

        "model_state_dict":
            model.module.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "scaler_state_dict":
            scaler.state_dict(),

        "history": history,
        "config": experiment_config
    }

    # Temporary file for safer saving
    temporary_path = CHECKPOINT.with_suffix(".tmp")

    torch.save(checkpoint, temporary_path)

    os.replace(temporary_path, CHECKPOINT)

    # Save training history
    pd.DataFrame(history).to_csv(
        OUTPUT / "training_history.csv",
        index=False
    )

    print(f"Checkpoint saved — Epoch {epoch + 1}")

# %% [markdown]
# ## 9. TransUNet Training
# 
# Entraînement End-to-End de TransUNet sur Synapse.
# 
# Pour chaque batch :
# 
# 1. Chargement des images et des masques.
# 2. Forward Propagation.
# 3. Calcul de Cross-Entropy et Dice Loss.
# 4. Backpropagation.
# 5. Mise à jour de tous les paramètres avec SGD.
# 6. Mise à jour du Learning Rate.
# 
# Le Learning Rate suit une décroissance polynomiale
# avec une puissance de 0.9, conformément au code officiel.
# 
# Un checkpoint est sauvegardé après chaque epoch.

# %%
session_start = time.monotonic()

session_budget = MAX_SESSION_HOURS * 3600

completed_epochs = start_epoch

print("Starting TransUNet training...")
print("Epochs :", EPOCHS)
print("Iterations :", TOTAL_ITERATIONS)

for epoch in range(start_epoch, EPOCHS):

    # Stop before exceeding the planned session budget
    elapsed = time.monotonic() - session_start

    previous_epoch_time = (
        history[-1]["epoch_seconds"] if history else 0
    )

    if elapsed + previous_epoch_time + 120 >= session_budget:
        print("Session time budget reached.")
        print("Resume training using the latest checkpoint.")
        break

    # Reproducible epoch initialization
    set_seed(SEED + epoch)

    model.train()

    epoch_start = time.perf_counter()

    running_loss = 0.0
    running_ce = 0.0
    running_dice = 0.0
    num_samples = 0

    progress_bar = tqdm(
        train_loader,
        desc=f"Epoch {epoch + 1}/{EPOCHS}",
        leave=True
    )

    for batch in progress_bar:

        # 1. Load data
        images = batch["image"].to(
            DEVICE,
            non_blocking=True
        )

        labels = batch["label"].long().to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        # 2. Forward Propagation
        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=USE_AMP
        ):
            outputs = model(images)

        # 3. Loss calculation in FP32
        outputs = outputs.float()

        loss_ce = criterion_ce(outputs, labels)

        loss_dice = criterion_dice(
            outputs,
            labels,
            softmax=True
        )

        loss = (
            CE_WEIGHT * loss_ce
            + DICE_WEIGHT * loss_dice
        )

        if not torch.isfinite(loss).item():
            raise RuntimeError("Non-finite loss detected")

        # 4. Backpropagation
        scaler.scale(loss).backward()

        # 5. Update model parameters
        scaler.step(optimizer)
        scaler.update()

        # 6. Polynomial Learning Rate Scheduler
        lr = BASE_LR * (
            1.0 - global_step / TOTAL_ITERATIONS
        ) ** 0.9

        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        global_step += 1

        # Store batch statistics
        current_batch_size = images.size(0)

        running_loss += loss.item() * current_batch_size
        running_ce += loss_ce.item() * current_batch_size
        running_dice += loss_dice.item() * current_batch_size

        num_samples += current_batch_size

        progress_bar.set_postfix({
            "Loss": f"{running_loss / num_samples:.4f}",
            "CE": f"{running_ce / num_samples:.4f}",
            "DiceLoss": f"{running_dice / num_samples:.4f}",
            "LR": f"{lr:.6f}"
        })

    # Epoch statistics
    epoch_loss = running_loss / num_samples
    epoch_ce = running_ce / num_samples
    epoch_dice = running_dice / num_samples

    epoch_seconds = time.perf_counter() - epoch_start

    history.append({
        "epoch": epoch + 1,
        "train_loss": epoch_loss,
        "ce_loss": epoch_ce,
        "dice_loss": epoch_dice,
        "learning_rate": lr,
        "epoch_seconds": epoch_seconds
    })

    completed_epochs = epoch + 1

    print(
        f"\nEpoch {epoch + 1}/{EPOCHS} | "
        f"Loss: {epoch_loss:.4f} | "
        f"CE: {epoch_ce:.4f} | "
        f"Dice Loss: {epoch_dice:.4f} | "
        f"Time: {epoch_seconds / 60:.2f} min"
    )

    # Save after every completed epoch
    save_checkpoint(epoch)

print("\nCompleted epochs :", completed_epochs)

if completed_epochs == EPOCHS:
    print("Training completed successfully!")
else:
    print("Training paused. Checkpoint available.")

# %% [markdown]
# ## 10. Training Curves
# 
# Visualisation de l'évolution de la fonction de perte
# au cours des epochs.
# 
# Les courbes permettent d'observer la convergence
# de l'entraînement et l'évolution du Learning Rate.

# %%
history_df = pd.DataFrame(history)

if history_df.empty:

    print("No completed epoch yet.")

else:

    plt.figure(figsize=(12, 6))

    plt.plot(
        history_df["epoch"],
        history_df["train_loss"],
        label="Total Loss",
        linewidth=2
    )

    plt.plot(
        history_df["epoch"],
        history_df["ce_loss"],
        label="Cross-Entropy Loss"
    )

    plt.plot(
        history_df["epoch"],
        history_df["dice_loss"],
        label="Dice Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("TransUNet Training Loss - Synapse")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.savefig(
        OUTPUT / "training_loss.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

# %%
if not history_df.empty:

    plt.figure(figsize=(10, 4))

    plt.plot(
        history_df["epoch"],
        history_df["learning_rate"]
    )

    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.title("Polynomial Learning Rate Schedule")

    plt.grid(alpha=0.3)

    plt.savefig(
        OUTPUT / "learning_rate.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

# %% [markdown]
# ## 11. Save Final TransUNet Model
# 
# Sauvegarde des poids finaux de TransUNet après
# l'entraînement complet sur Synapse.
# 
# Le modèle sauvegardé contient les paramètres adaptés
# du CNN et du Transformer, ainsi que les paramètres
# appris du décodeur et de la Segmentation Head.

# %%
FINAL_MODEL = OUTPUT / "transunet_synapse.pth"

if completed_epochs == EPOCHS:

    torch.save(
        model.module.state_dict(),
        FINAL_MODEL
    )

    print("Final TransUNet model saved!")
    print("Path :", FINAL_MODEL)

    print(
        "Model size :",
        round(FINAL_MODEL.stat().st_size / 1024**2, 2),
        "MiB"
    )

else:

    print("Training is not finished yet.")
    print("Completed epochs :", completed_epochs)
    print("Resume using :", CHECKPOINT)

# %% [markdown]
# ## 12. Final Results Verification

# %%
for file in sorted(OUTPUT.iterdir()):
    if file.is_file():
        print(f"{file.name:35s} {file.stat().st_size / 1024**2:10.2f} MiB")
