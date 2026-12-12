# TransUNet — AI-Powered Medical Image Segmentation

**An end-to-end deep learning project for multi-organ segmentation of abdominal CT scans**, combining a hybrid CNN–Vision Transformer model, multi-GPU training, quantitative 3D evaluation, and an interactive Gradio application for local inference.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-Interactive%20Demo-F97316)
![Kaggle](https://img.shields.io/badge/Kaggle-Training-20BEFF?logo=kaggle&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-Multi--GPU-76B900?logo=nvidia&logoColor=white)

[Interactive demo](#interactive-demo) · [Architecture](#architecture-and-workflow) · [Experimental results](#experimental-results) · [Installation](#run-the-demo-locally) · [Training & evaluation](#training-and-evaluation-on-kaggle)

| Training | Test set | Mean Dice (official code) | Mean HD95 |
|:---:|:---:|:---:|:---:|
| 150 epochs | 12 CT volumes | **77.10%** | **35.20** |

## Overview

Automated medical image segmentation assigns an anatomical class to each pixel in a CT scan. This project implements a complete machine learning pipeline for segmenting eight abdominal organs using the **TransUNet R50-ViT-B/16** architecture introduced by Chen et al. (2021).

The hybrid encoder combines ResNetV2 convolutional features with the global context of a Vision Transformer. Starting from Google's ImageNet-21k pretrained hybrid encoder, the entire segmentation network is fine-tuned on Synapse, including a newly initialized decoder and segmentation head. No Synapse-trained checkpoint is used for initialization.

## Key features

- **Computer vision:** multi-class semantic segmentation of eight abdominal organs using a hybrid CNN–Transformer architecture.
- **Transfer learning:** full fine-tuning of 105.28 million trainable parameters on preprocessed CT slices.
- **GPU training:** two Tesla T4 GPUs, automatic mixed precision, polynomial learning rate decay and checkpoint recovery.
- **Model evaluation:** slice-wise inference, 3D mask reconstruction, Dice and HD95 metrics on 12 independent test volumes, and per-organ error analysis.
- **Interactive application:** live CPU/GPU inference, patient and slice selection, segmentation overlays and per-organ Dice scores with Gradio.
- **ML engineering:** organized training and evaluation notebooks, Python scripts, saved experimental artifacts and documented model setup.

This project is intended for research and education, not clinical diagnosis.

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

This example illustrates a limitation of the trained model: the spleen is missed, while the aorta is segmented well. Both-empty organ masks are excluded from the slice mean; one-empty masks score zero. The **48.01% slice Dice is not the 3D benchmark Dice of 77.10%**. The observed CPU time includes preprocessing and postprocessing and is not a hardware benchmark or a guaranteed latency.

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

| Metric | Published baseline | Trained model | Difference |
|---|---:|---:|---:|
| Mean Dice (%) ↑ | 77.48 | **77.10** | −0.38 pp |
| Reported HD / project HD95 ↓ | 31.69 | **35.20** | +3.51 |

The trained model achieves a mean Dice of **77.10%** on the 12 independent CT volumes under the official evaluation protocol, within 0.38 percentage points of the published TransUNet baseline. The published paper reports HD; the project computes MedPy HD95 without explicit physical voxel spacing. The distance comparison is meaningful only if metric and spacing conventions match.

![Quantitative comparison with the original paper](results/evaluation/comparison_with_paper.png)

### Critical analysis: empty masks

The official metric implementation returns Dice 1 and HD95 0 when the reference is empty but the prediction is not. We observed one such false-positive pair among 96 patient–organ pairs (case0035, gallbladder). The project reports both the unchanged official protocol for benchmark comparability and a separate corrected calculation:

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

### 1. Clone the repository and obtain the required assets

```bash
git clone https://github.com/MDMAK04/TransUNet-Medical-Image-Segmentation.git
cd TransUNet-Medical-Image-Segmentation
```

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

## Training and evaluation on Kaggle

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

The training pipeline follows the main configuration of the published TransUNet baseline, with differences in hardware, precision, software environment and available slice count. Exact bitwise reproducibility is not claimed. The training notebook in the initial repository package was reconstructed with the resume fix, not a final executed export; the original executed notebook and full-resolution plots are available from the saved Kaggle run. The evaluation notebook in that package includes actual recorded outputs plus appended final summary cells. Exported scripts were syntax-checked, not independently run end-to-end. The original exported CSV files are preferred over rounded tables when available.

## References and credits

- Chen, J. et al. (2021). *TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation*. [arXiv:2102.04306v1](https://arxiv.org/abs/2102.04306v1).
- [Original TransUNet implementation](https://github.com/Beckschen/TransUNet).
- [Google Research Vision Transformer](https://github.com/google-research/vision_transformer) — pretrained hybrid encoder.

This project builds on the official TransUNet architecture and source code. Project-specific work includes the Kaggle training and checkpoint recovery workflow, independent evaluation and empty-mask analysis, and the interactive Gradio inference application. Credit for the original architecture and source code belongs to the original authors; the upstream license is retained in [`src/LICENSE`](src/LICENSE). Do not redistribute medical images, volumes, trained weights or screenshots without appropriate permission under the applicable data-use terms. This project is not intended for clinical diagnosis.
