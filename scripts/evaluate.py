# Export of notebook code for Kaggle; install dependencies before running.
from IPython.display import display


# %% [markdown]
# # TransUNet: Evaluation on Synapse
# 
# Evaluation du modèle TransUNet entraîné pendant 150 epochs
# sur le dataset Synapse.
# 
# ## Objectives
# 
# - Charger les poids obtenus pendant le Full Fine-tuning.
# - Réaliser l'inférence sur les 12 volumes de test.
# - Calculer le Dice Score et le HD95.
# - Visualiser les segmentations prédites.
# - Comparer nos résultats avec ceux de Chen et al. (2021).
# 
# ## References
# 
# - Paper: https://arxiv.org/abs/2102.04306v1
# - Official code: https://github.com/Beckschen/TransUNet

# %% [markdown]
# ## 1. Environment Setup
# 
# Installation des dépendances et préparation du GPU
# pour l'évaluation de TransUNet.

# %%
# %pip install -q ml-collections medpy SimpleITK

# %%
import sys
import copy
import json
import time

from pathlib import Path

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import SimpleITK as sitk

from torch.utils.data import DataLoader
from tqdm.auto import tqdm

DEVICE = torch.device("cuda:0")

assert torch.cuda.is_available(), "Enable GPU first"

print("PyTorch :", torch.__version__)
print("GPU :", torch.cuda.get_device_name(0))
print("Device :", DEVICE)

# %% [markdown]
# ## 2. Dataset and Trained Model Paths
# 
# Localisation du dataset Synapse, du code source officiel
# et des poids obtenus après les 150 epochs d'entraînement.
# 
# Les résultats de l'évaluation seront enregistrés
# dans /kaggle/working/Evaluation_results.

# %%
INPUT = Path("/kaggle/input")

SOURCE = next(INPUT.rglob("project_TransUNet"))

CODE = SOURCE / "TransUNet"
TEST = SOURCE / "data/Synapse/test_vol_h5"
LIST_DIR = CODE / "lists/lists_Synapse"

MODEL_PATH = next(
    INPUT.rglob("transunet_synapse.pth")
)

TRAINING_RESULTS = MODEL_PATH.parent

OUTPUT = Path("/kaggle/working/Evaluation_results")
OUTPUT.mkdir(parents=True, exist_ok=True)

PREDICTIONS = OUTPUT / "predictions"
PREDICTIONS.mkdir(exist_ok=True)

assert TEST.is_dir()
assert MODEL_PATH.is_file()
assert (TRAINING_RESULTS / "config.json").is_file()

print("Source code :", CODE)
print("Test dataset :", TEST)
print("Trained model :", MODEL_PATH)

print("Test volumes :", len(list(TEST.glob("*.h5"))))

print("Model size :",
      round(MODEL_PATH.stat().st_size / 1024**2, 2),
      "MiB")

# %% [markdown]
# ## 3. Experimental Configuration
# 
# Récupération de la configuration sauvegardée pendant
# l'entraînement afin de reconstruire exactement
# la même architecture TransUNet.

# %%
with open(TRAINING_RESULTS / "config.json") as f:
    config_train = json.load(f)

MODEL_NAME = config_train["model"]
IMG_SIZE = config_train["img_size"]
PATCH_SIZE = config_train["patch_size"]
NUM_CLASSES = config_train["num_classes"]
N_SKIP = config_train["n_skip"]

print("Model :", MODEL_NAME)
print("Image size :", IMG_SIZE)
print("Patch size :", PATCH_SIZE)
print("Number of classes :", NUM_CLASSES)
print("Skip-connections :", N_SKIP)

# %% [markdown]
# ## 4. Load Trained TransUNet
# 
# Reconstruction de l'architecture officielle TransUNet
# et chargement des poids appris sur Synapse.
# 
# Le modèle est placé en mode evaluation.
# Aucun nouvel entraînement n'est effectué.

# %%
sys.path.insert(0, str(CODE / "datasets"))
sys.path.insert(0, str(CODE))

from networks.vit_seg_modeling import VisionTransformer
from networks.vit_seg_modeling import CONFIGS

from dataset_synapse import Synapse_dataset
from utils import test_single_volume

# Reconstruct official architecture
config = copy.deepcopy(CONFIGS[MODEL_NAME])

config.n_classes = NUM_CLASSES
config.n_skip = N_SKIP

config.patches.grid = (
    IMG_SIZE // PATCH_SIZE,
    IMG_SIZE // PATCH_SIZE
)

model = VisionTransformer(
    config,
    img_size=IMG_SIZE,
    num_classes=NUM_CLASSES
)

# Load our trained weights
state_dict = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(state_dict, strict=True)

del state_dict

model = model.to(DEVICE)

# Evaluation mode
model.eval()

print("Trained TransUNet loaded successfully!")

print("Total parameters :",
      f"{sum(p.numel() for p in model.parameters()):,}")

print("Training mode :", model.training)

# %% [markdown]
# ## 5. Test Dataset and DataLoader
# 
# Chargement des 12 volumes CT de test en utilisant
# la classe officielle Synapse_dataset.
# 
# Contrairement à l'entraînement, nous chargeons ici
# des volumes 3D complets au format H5.
# 
# Aucune Data Augmentation n'est appliquée.

# %%
test_dataset = Synapse_dataset(
    base_dir=str(TEST),
    list_dir=str(LIST_DIR),
    split="test_vol"
)

test_loader = DataLoader(
    test_dataset,
    batch_size=1,
    shuffle=False,
    num_workers=0
)

print("Number of test volumes :", len(test_dataset))

print("\nTest cases :")

for case in test_dataset.sample_list:
    print(case.strip())

assert len(test_dataset) == 12

# %% [markdown]
# ## 6. Test Volume Inspection
# 
# Inspection des dimensions d'un volume médical avant
# l'inférence afin de comprendre le passage du volume 3D
# aux coupes 2D traitées par TransUNet.

# %%
sample = test_dataset[0]

volume = sample["image"]
label = sample["label"]

print("Patient :", sample["case_name"])
print("Image volume :", volume.shape)
print("Ground Truth volume :", label.shape)
print("Number of slices :", volume.shape[0])

print("Classes :", np.unique(label))

# %% [markdown]
# ## 7. Evaluation Metrics
# 
# Evaluation quantitative des segmentations avec :
# 
# - Dice Similarity Coefficient (DSC).
# - 95th Percentile Hausdorff Distance (HD95).
# 
# Les métriques sont calculées sur les volumes 3D
# pour chacune des huit classes anatomiques.
# 
# La classe Background est exclue de la moyenne.

# %%
from utils import test_single_volume

# %% [markdown]
# ## 8. TransUNet Evaluation
# 
# Inférence sur les 12 volumes indépendants de test
# en utilisant la fonction officielle test_single_volume.
# 
# Les métriques sont calculées pour chaque patient
# et chaque organe.
# 
# Les volumes prédits sont sauvegardés au format NIfTI
# pour permettre leur visualisation ultérieure.

# %%
all_results = []

evaluation_start = time.perf_counter()

model.eval()

for batch in tqdm(test_loader, desc="Evaluating Synapse"):

    image = batch["image"]
    label = batch["label"]

    case_name = batch["case_name"][0]

    start = time.perf_counter()

    # Official TransUNet inference
    with torch.inference_mode():

        metrics = test_single_volume(
            image=image,
            label=label,
            net=model,
            classes=NUM_CLASSES,
            patch_size=[IMG_SIZE, IMG_SIZE],
            test_save_path=str(PREDICTIONS),
            case=case_name,
            z_spacing=1
        )

    metrics = np.asarray(metrics)

    # Check empty organ masks
    prediction = sitk.GetArrayFromImage(
        sitk.ReadImage(
            str(PREDICTIONS / f"{case_name}_pred.nii.gz")
        )
    )

    ground_truth = label.squeeze(0).numpy()

    for class_id in range(1, NUM_CLASSES):

        pred_present = bool(
            np.any(prediction == class_id)
        )

        gt_present = bool(
            np.any(ground_truth == class_id)
        )

        all_results.append({
            "patient": case_name,
            "class_id": class_id,
            "dice": float(metrics[class_id - 1, 0]),
            "hd95": float(metrics[class_id - 1, 1]),
            "prediction_present": pred_present,
            "ground_truth_present": gt_present
        })

    duration = time.perf_counter() - start

    print(
        f"{case_name} | "
        f"Dice: {metrics[:, 0].mean() * 100:.2f}% | "
        f"HD95: {metrics[:, 1].mean():.2f} | "
        f"Time: {duration:.2f}s"
    )

    pd.DataFrame(all_results).to_csv(
        OUTPUT / "metrics_per_patient.csv",
        index=False
    )

    del prediction, ground_truth, image, label, batch

results_df = pd.DataFrame(all_results)

evaluation_seconds = (
    time.perf_counter() - evaluation_start
)

print("\nEvaluation completed!")
print("Total time :", evaluation_seconds / 60, "min")

# %% [markdown]
# ## 9. Quantitative Results
# 
# Calcul des performances moyennes sur les 12 volumes
# de test et les huit organes.
# 
# Les résultats sont agrégés selon le protocole
# d'évaluation du repository officiel.

# %%
assert len(results_df) == 12 * 8

organ_results = (
    results_df
    .groupby("class_id")[["dice", "hd95"]]
    .mean()
    .reset_index()
)

organ_results["dice_percent"] = (
    organ_results["dice"] * 100
)

mean_dice = organ_results["dice_percent"].mean()
mean_hd95 = organ_results["hd95"].mean()

print("=" * 45)
print("FINAL TRANSUNET RESULTS")
print("=" * 45)

print(f"Mean Dice Score : {mean_dice:.2f}%")
print(f"Mean HD95       : {mean_hd95:.2f}")

print("=" * 45)

display(organ_results.round(4))

organ_results.to_csv(
    OUTPUT / "metrics_per_organ.csv",
    index=False
)

# %%
empty_cases = results_df[
    (~results_df["prediction_present"]) |
    (~results_df["ground_truth_present"])
]

print("Empty-mask cases :", len(empty_cases))

display(empty_cases)

# %% [markdown]
# ## 10. Comparison with the Original Paper
# 
# Comparaison des performances de notre reproduction
# avec les résultats de TransUNet rapportés par
# Chen et al. (2021) sur Synapse.

# %%
comparison = pd.DataFrame({
    "Metric": ["Mean Dice (%)", "Mean HD95"],
    "Original Paper": [77.48, 31.69],
    "Our TransUNet": [mean_dice, mean_hd95]
})

comparison["Difference"] = (
    comparison["Our TransUNet"]
    - comparison["Original Paper"]
)

display(comparison.round(2))

comparison.to_csv(
    OUTPUT / "comparison_with_paper.csv",
    index=False
)

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

names = ["Original Paper", "Our TransUNet"]
colors = ["steelblue", "seagreen"]

bars = axes[0].bar(
    names,
    [77.48, mean_dice],
    color=colors
)

axes[0].bar_label(bars, fmt="%.2f%%")
axes[0].set_ylim(0, 105)
axes[0].set_title("Dice Score (Higher is better)")
axes[0].set_ylabel("Dice (%)")

bars = axes[1].bar(
    names,
    [31.69, mean_hd95],
    color=colors
)

axes[1].bar_label(bars, fmt="%.2f")
axes[1].set_title("HD95 (Lower is better)")
axes[1].set_ylim(
    0, max(31.69, mean_hd95) * 1.2
)

plt.tight_layout()

plt.savefig(
    OUTPUT / "comparison_with_paper.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# %% [markdown]
# ## 11. Qualitative Evaluation
# 
# Visualisation des images CT, des masques Ground Truth,
# des prédictions de TransUNet et de leur superposition.
# 
# Cette analyse permet d'observer les erreurs
# de segmentation et la qualité des contours.

# %%
from matplotlib.colors import ListedColormap

colors = [
    "black", "blue", "green", "red",
    "cyan", "magenta", "yellow",
    "orange", "white"
]

cmap = ListedColormap(colors)

def show_prediction(case_name, slice_index=None):

    image = sitk.GetArrayFromImage(
        sitk.ReadImage(
            str(PREDICTIONS / f"{case_name}_img.nii.gz")
        )
    )

    gt = sitk.GetArrayFromImage(
        sitk.ReadImage(
            str(PREDICTIONS / f"{case_name}_gt.nii.gz")
        )
    )

    pred = sitk.GetArrayFromImage(
        sitk.ReadImage(
            str(PREDICTIONS / f"{case_name}_pred.nii.gz")
        )
    )

    if slice_index is None:

        counts = [
            len(np.unique(s[s > 0]))
            for s in gt
        ]

        slice_index = int(np.argmax(counts))

    img = image[slice_index]
    mask_gt = gt[slice_index]
    mask_pred = pred[slice_index]

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))

    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("CT Image")

    axes[1].imshow(
        mask_gt, cmap=cmap,
        vmin=0, vmax=8
    )
    axes[1].set_title("Ground Truth")

    axes[2].imshow(
        mask_pred, cmap=cmap,
        vmin=0, vmax=8
    )
    axes[2].set_title("Prediction")

    axes[3].imshow(img, cmap="gray")

    axes[3].imshow(
        np.ma.masked_equal(mask_pred, 0),
        cmap=cmap,
        vmin=0, vmax=8,
        alpha=0.5
    )

    axes[3].set_title("Prediction Overlay")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"{case_name} - Slice {slice_index}"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT / f"{case_name}_visualization.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.show()

# %%
show_prediction("case0002")

# %% [markdown]
# ## 12. Save Evaluation Results
# 
# Sauvegarde des résultats quantitatifs, des comparaisons
# et des visualisations pour la documentation du projet
# et la future publication sur GitHub.

# %%
summary = {
    "model": MODEL_NAME,
    "dataset": "Synapse",
    "training_epochs": 150,
    "test_volumes": len(test_dataset),
    "number_of_organs": 8,
    "mean_dice_percent": float(mean_dice),
    "mean_hd95": float(mean_hd95),
    "paper_dice_percent": 77.48,
    "paper_hd": 31.69,
    "dice_difference": float(mean_dice - 77.48),
    "empty_mask_cases": int(len(empty_cases)),
    "evaluation_time_seconds": evaluation_seconds,
    "gpu": torch.cuda.get_device_name(0)
}

with open(OUTPUT / "evaluation_summary.json", "w") as f:
    json.dump(summary, f, indent=4)

print(json.dumps(summary, indent=4))

# %% [markdown]
# ## 13. Corrected Evaluation — Empty Mask Handling
# 
# Le code officiel de TransUNet attribue un Dice de 1
# lorsque la prédiction est non vide et le Ground Truth vide.
# 
# Nous corrigeons cette convention afin de pénaliser
# correctement les faux positifs.
# 
# Les résultats officiels sont conservés séparément
# pour garantir la transparence de la reproduction.

# %%
corrected_df = results_df.copy()

false_positive = (
    corrected_df["prediction_present"]
    & ~corrected_df["ground_truth_present"]
)

false_negative = (
    ~corrected_df["prediction_present"]
    & corrected_df["ground_truth_present"]
)

both_empty = (
    ~corrected_df["prediction_present"]
    & ~corrected_df["ground_truth_present"]
)

# Correct Dice
corrected_df.loc[
    false_positive | false_negative, "dice"
] = 0.0

corrected_df.loc[both_empty, "dice"] = 1.0

# HD95 is undefined when one or both masks are empty
corrected_df.loc[
    false_positive | false_negative | both_empty,
    "hd95"
] = np.nan

corrected_dice = corrected_df["dice"].mean() * 100
corrected_hd95 = corrected_df["hd95"].mean()

print("Official Dice :", round(mean_dice, 2), "%")
print("Corrected Dice :", round(corrected_dice, 2), "%")

print("Official HD95 :", round(mean_hd95, 2))
print("HD95 on non-empty pairs :", round(corrected_hd95, 2))

print("False positive masks :", false_positive.sum())
print("Valid HD95 pairs :", corrected_df["hd95"].count())

corrected_df.to_csv(
    OUTPUT / "metrics_corrected.csv",
    index=False
)

# %%
show_prediction("case0002")

# %% [markdown]
# ## 14. Qualitative Analysis of Different Test Cases
# 
# Comparaison visuelle des segmentations sur des patients
# présentant différents niveaux de performance.
# 
# Cette analyse permet d'identifier les points forts
# et les limites du modèle TransUNet.

# %%
# Best segmentation
show_prediction("case0022")

# Intermediate segmentation
show_prediction("case0001")

# Most challenging segmentation
show_prediction("case0003")

# High HD95
show_prediction("case0038")

# Empty-mask anomaly
show_prediction("case0035")

# %% [markdown]
# ## 15. Final Evaluation Summary

# %%
summary.update({
    "corrected_mean_dice_percent": float(corrected_dice),
    "hd95_non_empty_pairs": float(corrected_hd95),
    "valid_hd95_pairs": int(corrected_df["hd95"].count()),
    "false_positive_masks": int(false_positive.sum()),
    "false_negative_masks": int(false_negative.sum()),
    "both_empty_masks": int(both_empty.sum())
})
with open(OUTPUT / "evaluation_summary.json", "w") as f:
    json.dump(summary, f, indent=4)
print(json.dumps(summary, indent=4))

# %% [markdown]
# ## 16. Evaluation Output Verification

# %%
for file in sorted(OUTPUT.iterdir()):
    if file.is_file():
        print(f"{file.name:40s} {file.stat().st_size / 1024**2:8.2f} MiB")
print("Saved prediction volumes :", len(list(PREDICTIONS.glob("*_pred.nii.gz"))))
