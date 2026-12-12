# TransUNet — Multi-Organ Medical Image Segmentation

Academic reproduction of **TransUNet (Chen et al., 2021)** on the Synapse abdominal CT segmentation benchmark, with a working local Gradio interface for interactive inference.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-Interactive%20Demo-F97316)
![Kaggle](https://img.shields.io/badge/Kaggle-Training-20BEFF?logo=kaggle&logoColor=white)

[Interactive demo](#interactive-demo) · [Experimental results](#experimental-results) · [Installation](#run-the-demo-locally) · [Reproduction](#reproduce-on-kaggle)

| Training | Test set | Mean Dice (official code) | Mean HD95 |
|:---:|:---:|:---:|:---:|
| 150 epochs | 12 CT volumes | **77.10%** | **35.20** |

## Overview

TransUNet combines local convolutional features with global context learned by a Vision Transformer. This project reproduces the official hybrid **R50-ViT-B/16** architecture and evaluates it on eight abdominal organs. The encoder is initialized from Google's ImageNet-21k pretrained hybrid weights; the entire segmentation network is then fine-tuned on Synapse. No Synapse-trained checkpoint is used for initialization.

The project covers training, checkpoint recovery, independent volume-level evaluation, a critical analysis of empty-mask metrics, and a local interactive application. It is intended for research and education only, not clinical diagnosis.

## Interactive demo

The Gradio application loads our trained model and runs a new forward pass on the selected CT slice. It is not a viewer of cached predictions. The interface provides:

- Patient selection and navigation through the axial CT slices.
- Original CT, reference mask, predicted mask and colored prediction overlay.
- Per-organ 2D Dice, mean slice Dice, and explicit empty-mask status.
- Measured inference duration and automatic CPU/CUDA selection (with compatible PyTorch).

### Application interface

![Gradio patient selection and medical image segmentation](results/demo/gradio_interface.png)

*Actual local application screenshot: case0001, axial slice 135 (zero-based index).*

### Live prediction and metrics

![Gradio predicted mask, overlay and per-organ Dice metrics](results/demo/gradio_segmentation_metrics.png)

| Demo example | Observed value |
|---|---:|
| Patient / slice | case0001 / 135 |
| Mean 2D Dice | 48.01% |
| Aorta Dice | 92.19% |
| Liver Dice | 14.40% |
| Spleen Dice | 0.00% |
| Stomach Dice | 85.45% |
| Inference pipeline time | 0.60 s (CPU) |

The example intentionally reports an imperfect result: the spleen is missed, while the aorta is segmented well. Both-empty organ masks are excluded from the slice mean; one-empty masks score zero. The **48.01% slice Dice is not the 3D benchmark Dice of 77.10%**. The observed CPU time includes preprocessing and postprocessing and is not a hardware benchmark or a guaranteed latency.

## Architecture and workflow

```mermaid
flowchart TD
    A[Axial CT slice] --> B[Resize to 224 x 224]
    B --> C[ResNetV2 encoder]
    C --> D[Patch and positional embeddings]
    D --> E[ViT-Base: 12 Transformer blocks]
    E --> F[Cascaded upsampling decoder]
    C -->|3 skip connections| F
    F --> G[Segmentation head: 9 classes]
    G --> H[Argmax and resize to original dimensions]
    H --> I[Predicted mask and overlay]
```

During evaluation, the 2D predictions are stacked in their original slice order to reconstruct a 3D mask for each test volume. The background is excluded from the organ-level evaluation. The application processes one slice at a time using cubic interpolation for the input and nearest-neighbor interpolation for the predicted labels.

## Dataset and experimental setup

The Synapse dataset contains abdominal CT volumes with annotations for eight organs: aorta, gallbladder, left kidney, right kidney, liver, pancreas, spleen and stomach. We retain the authors' volume-level separation and the supplied preprocessed data. The 18 training volumes contain 2,211 available training slices; 12 independent volumes are reserved for evaluation. The paper reports 2,212 training slices; our supplied archive contains 2,211.

| Parameter | Value |
|---|---|
| Model | R50-ViT-B/16 TransUNet |
| Trainable parameters | 105,277,081 |
| Input resolution / effective patch size | 224 × 224 / 16 |
| Output classes | 8 organs + background |
| Skip connections | 3 |
| Initialization | ImageNet-21k hybrid encoder; newly initialized decoder and head |
| Training strategy | End-to-end full fine-tuning |
| Epochs / batch iterations | 150 / 13,950 |
| Global batch size | 24 (12 per GPU for full batches) |
| Optimizer | SGD, momentum 0.9, weight decay 0.0001 |
| Initial learning rate | 0.01, polynomial decay (power 0.9) |
| Loss | 0.5 Cross-Entropy + 0.5 Dice Loss |
| Training hardware | 2 × NVIDIA Tesla T4 (Kaggle) |
| Precision | Automatic mixed precision |

An out-of-memory kernel restart occurred after epoch 126. The saved checkpoint restored the model, optimizer, gradient scaler and training history, allowing training to resume at epoch 127 and finish at epoch 150. The final model is approximately 401.77 MiB.

## Experimental results

### Quantitative evaluation

| Metric | Original paper | Our reproduction | Difference |
|---|---:|---:|---:|
| Mean Dice (%) ↑ | 77.48 | **77.10** | −0.38 pp |
| Reported HD / reproduced HD95 ↓ | 31.69 | **35.20** | +3.51 |

Our Dice is close to the published baseline, but does not exceed it. The original paper reports HD; our code computes MedPy HD95 without explicit physical voxel spacing. The distance comparison is meaningful only if metric and spacing conventions match.

![Quantitative comparison with the original paper](results/evaluation/comparison_with_paper.png)

### Critical analysis: empty masks

The official metric implementation returns Dice 1 and HD95 0 when the reference is empty but the prediction is not. We observed one such false-positive pair among 96 patient–organ pairs (case0035, gallbladder). We report the unchanged official protocol for reproducibility and a separate corrected calculation:

| Metric | Official implementation | Corrected evaluation |
|---|---:|---:|
| Mean Dice (%) | 77.10 | 76.06 |
| Mean HD95 | 35.20 | 35.57 |
| Valid HD95 pairs | 96 under official convention | 95 non-empty pairs |

HD95 is undefined when one or both masks are empty under our corrected convention. The corrected HD95 uses a different denominator and is not directly comparable to the official average. This correction affects evaluation only; it does not change the model or its predictions.

### Training convergence

The combined training loss decreased from 0.5375 at epoch 1 to 0.0316 at epoch 150. The polynomial learning rate schedule continued after checkpoint recovery. The training curves below are screenshots of the completed run. A decreasing training loss alone cannot establish the absence of overfitting.

![Training loss curves](results/training/training_loss_screenshot.png)

![Polynomial learning rate schedule](results/training/learning_rate_screenshot.png)

### Qualitative evaluation

The examples below contrast a strong test case with a difficult one. Each figure shows one slice; the quoted Dice values refer to the entire 3D volume under the official protocol.

**case0022 — volume Dice 89.66%**

![Case0022 segmentation](results/figures/case0022_visualization.png)

**case0003 — volume Dice 59.63%**

![Case0003 segmentation](results/figures/case0003_visualization.png)

The model still struggles with small organs, class imbalance and difficult anatomy. Slice-level inference does not explicitly model inter-slice relationships. The application is not validated for clinical use or raw DICOM input.

## Run the demo locally

### 1. Obtain the required assets

The medical data and trained weights are deliberately kept out of Git. Obtain authorized access to the Kaggle resources below, then run [`demo/prepare_assets_kaggle.py`](demo/prepare_assets_kaggle.py) in a CPU Kaggle notebook with the original dataset/code and the saved training output attached. Download and extract the generated archive into the repository root. The default demo uses three test patients: case0001, case0003 and case0022.

```text
src/networks/                         # Exact official architecture
weights/transunet_synapse.pth         # Our trained model (150 epochs)
weights/config.json                   # Saved training configuration
data/test_vol_h5/                     # Authorized preprocessed H5 test volumes
```

### 2. Install dependencies (Windows PowerShell)

From the repository root, with Python 3.11 installed:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r demo/requirements.txt
```

### 3. Start the application

```powershell
.\.venv\Scripts\python.exe demo/app.py --device cpu
```

Open **http://127.0.0.1:7860** in your browser, select a patient and slice, and click **Segmenter**. The model loads once and performs inference without gradient computation or weight updates. To use a compatible NVIDIA GPU, install the corresponding CUDA build of [PyTorch](https://pytorch.org/get-started/locally/) and launch with `--device auto`.

The server is local-only (`share=False`). Stop it with `Ctrl+C`. See [the demo documentation](demo/README.md) for additional details and custom asset paths.

## Repository structure

```text
TransUNet-Medical-Image-Segmentation/
├── demo/
│   ├── app.py
│   ├── inference.py
│   ├── prepare_assets_kaggle.py
│   ├── requirements.txt
│   └── README.md
├── notebooks/
│   ├── 02_TransUNet_Training.ipynb
│   └── 03_TransUNet_Evaluation.ipynb
├── scripts/
│   ├── train.py
│   └── evaluate.py
├── src/                      # Official TransUNet source and license
├── results/
│   ├── training/
│   ├── evaluation/
│   ├── figures/
│   └── demo/
│       ├── gradio_interface.png
│       └── gradio_segmentation_metrics.png
├── .gitignore
└── README.md
```

Local-only folders: `data/`, `weights/` and `.venv/`. The notebooks and exported training/evaluation scripts target Kaggle, while the Gradio application runs locally.

## Reproduce on Kaggle

1. Attach the authorized Synapse dataset and exact original code, including the ImageNet checkpoint `R50+ViT-B_16.npz` for training.
2. Run the [training notebook](notebooks/02_TransUNet_Training.ipynb) using two GPUs. The checkpoint mechanism supports interrupted training.
3. Save the outputs, including `transunet_synapse.pth` and `config.json`.
4. Attach the saved training outputs and original dataset/code to the [evaluation notebook](notebooks/03_TransUNet_Evaluation.ipynb). Enable a GPU and run the cells in order to obtain the 3D metrics and figures.

| Resource | Link |
|---|---|
| Training notebook and model outputs | [Kaggle — Training](https://www.kaggle.com/code/mohammedelmakhloufi/transunet-synapse-training) |
| Evaluation notebook and results | [Kaggle — Evaluation](https://www.kaggle.com/code/mohammedelmakhloufi/transunet-synapse-evaluation) |
| Synapse data preparation | [Official instructions](https://github.com/Beckschen/TransUNet/blob/main/datasets/README.md) |
| Original architecture | [Beckschen/TransUNet](https://github.com/Beckschen/TransUNet) |

Kaggle resources may require account access or owner permission. Paths in the notebooks may need adjustment if the input layout changes.

### Reproducibility notes

The original paper and this reproduction use the same main model configuration but differ in hardware, precision, software environment and available slice count. Exact bitwise reproducibility is not claimed. The training notebook in the initial repository package was reconstructed with the resume fix, not a final executed export; the original executed notebook and full-resolution plots are available from the saved Kaggle run. The evaluation notebook in that package includes actual recorded outputs plus appended final summary cells. Exported scripts were syntax-checked, not independently run end-to-end. The original exported CSV files are preferred over rounded tables when available.

## References and credits

- Chen, J. et al. (2021). *TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation*. [arXiv:2102.04306v1](https://arxiv.org/abs/2102.04306v1).
- [Original TransUNet implementation](https://github.com/Beckschen/TransUNet).
- [Google Research Vision Transformer](https://github.com/google-research/vision_transformer) — pretrained hybrid encoder.

This repository is an academic reproduction with additional training recovery, metric analysis and an interactive Gradio demo. Credit for the original architecture and source code belongs to its authors; retain the upstream license in `src/`. Do not redistribute medical images, volumes, trained weights or screenshots without appropriate permission under the applicable data-use terms. This project is not intended for clinical diagnosis.
