# TransUNet — Medical Image Segmentation

Academic reproduction of the 2021 TransUNet paper on the Synapse multi-organ CT segmentation benchmark using PyTorch and Kaggle.

## Overview

The official R50-ViT-B/16 TransUNet architecture combines a hybrid ResNetV2–Vision Transformer encoder, a cascaded upsampling decoder and three skip connections. The encoder was initialized with the Google ImageNet-21k checkpoint; the complete network was then fine-tuned on Synapse. No Synapse-trained checkpoint was used for initialization.

## Experimental setup

| Parameter | Value |
|---|---|
| Training data | 2,211 axial slices from 18 volumes |
| Test data | 12 independent volumes |
| Input size | 224 × 224 |
| Classes | 8 organs + background |
| Trainable parameters | 105,277,081 |
| Epochs | 150 |
| Batch size | 24 (global) |
| Optimizer | SGD, momentum 0.9, weight decay 0.0001 |
| Initial learning rate | 0.01, polynomial decay (power 0.9) |
| Loss | 0.5 Cross-Entropy + 0.5 Dice Loss |
| Hardware | 2 Tesla T4 GPUs for training |
| Precision | Automatic mixed precision for training |

Training resumed successfully after an out-of-memory kernel restart following epoch 126. The final model was saved after epoch 150 (13,950 batch iterations).

## Results

| Metric | Original paper | Our reproduction |
|---|---:|---:|
| Mean Dice (%) ↑ | 77.48 | 77.10 |
| Reported HD / our HD95 ↓ | 31.69 | 35.20 |

The Dice difference is approximately -0.38 percentage points. The paper reports HD; our evaluation uses MedPy HD95 without explicit physical voxel spacing. Distance comparison requires matching conventions.

The official implementation assigns Dice 1 and HD95 0 to a non-empty prediction with an empty reference mask. We observed one such pair among 96 patient–organ pairs. A separate evaluation correcting empty-mask handling yields a mean Dice of **76.06%** and an HD95 of **35.57** over the 95 non-empty pairs. The latter is not directly comparable with the official mean because the set of evaluated pairs differs. This is an evaluation correction, not a new trained model.

## Training curves

The following are cropped screenshots of the actual completed training run. Replace them with the original PNG files exported from Kaggle when available.

![Training loss curves](results/training/training_loss_screenshot.png)

![Learning rate schedule](results/training/learning_rate_screenshot.png)

## Evaluation comparison

![Comparison with the original paper](results/evaluation/comparison_with_paper.png)

## Qualitative results

The example below is an actual notebook output for case0022. The figure shows one slice; metrics refer to the full 3D volume. Only share medical images if permitted by the dataset terms.

![Case0022 segmentation](results/figures/case0022_visualization.png)

## File provenance

- Training notebook: reconstruction from the earlier shared notebook, with the resume/DataParallel fix; not the final executed export. Training outputs were cleared to avoid implying a new execution.
- Evaluation notebook: saved outputs from the shared evaluation notebook, with the last two summary/verification cells appended (not executed here).
- Python scripts are exports of the notebook code, designed for Kaggle with dependencies installed. They have been syntax-checked, not run.
- Evaluation chart and segmentation images were extracted directly from notebook outputs. The per-organ CSV contains the rounded displayed values. The summary is based on the recorded JSON and the verified single empty-mask correction.
- The full training history CSV, exact per-patient/per-organ CSVs, original training plot PNGs and official source archive are not in this package. Retrieve them from the saved Kaggle outputs and the original authorized dataset. The notebooks already import the official code from Kaggle.

## Repository structure

```text
notebooks/
  02_TransUNet_Training.ipynb
  03_TransUNet_Evaluation.ipynb
results/
  training/
  evaluation/
  figures/
scripts/
  train.py
  evaluate.py
```

## Run on Kaggle

1. Attach the authorized Synapse data and official TransUNet source archive. The training notebook also needs the original R50+ViT-B_16.npz ImageNet checkpoint.
2. Open the training notebook and enable the two-GPU accelerator. Run the cells in order. Training checkpoints can be used to resume an interrupted session.
3. Save the training notebook output, including `transunet_synapse.pth` and `config.json`.
4. Open the evaluation notebook, attach the same data/code input and the saved training output, enable a GPU, and run the cells in order.

The notebooks are designed for Kaggle, not a standalone local Python installation. Adjust input paths if the Kaggle resource layout changes.

- [Training notebook and trained weights](https://www.kaggle.com/code/mohammedelmakhloufi/transunet-synapse-training)
- [Evaluation notebook](https://www.kaggle.com/code/mohammedelmakhloufi/transunet-synapse-evaluation)
- [Original source code](https://github.com/Beckschen/TransUNet)
- [Official data preparation instructions](https://github.com/Beckschen/TransUNet/blob/main/datasets/README.md)

Kaggle resources may require account access or permission from their owner. Dataset files, pretrained weights, checkpoints and medical volumes are not included in this repository. Review dataset terms before sharing medical images, including notebook outputs and screenshots.

## References and credits

Chen, J. et al. (2021). *TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation*. [arXiv:2102.04306v1](https://arxiv.org/abs/2102.04306v1).

This repository is an academic reproduction, not the original TransUNet implementation. Credit for the model and original code belongs to the authors. The pretrained encoder originates from [Google Research Vision Transformer](https://github.com/google-research/vision_transformer).
