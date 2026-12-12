# TransUNet — interactive local demo

Research/educational demo only, not a clinical tool. Uses the actual trained Synapse model and already-preprocessed H5 test slices. No retraining, no raw DICOM input. The single-slice Dice is distinct from the published 3D Dice/HD95.

## Setup (Windows PowerShell, from repository root)

1. Use a separate Kaggle CPU notebook with the `TransUNet-Synapse` dataset and saved `TransUNet_Synapse_Training` outputs. Paste/run `demo/prepare_assets_kaggle.py`. Download the resulting ZIP locally, and extract its contents into the repository root (not into `demo/`). It contains `src/`, `data/test_vol_h5/`, `weights/`. Keep data and weights private and out of Git. The default archive contains three test cases only. Verify data-use terms before downloading or displaying images to others.
2. Install Python 3.11 or 3.12 and run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r demo/requirements.txt
.\.venv\Scripts\python.exe demo/app.py --device cpu
```

3. Open http://127.0.0.1:7860. Choose a patient and a slice, click **Segmenter**. To use CUDA, install the appropriate PyTorch CUDA build from https://pytorch.org/get-started/locally/ and use `--device auto`. Other paths can be passed via `--source`, `--weights`, `--config`, `--data`.

The model uses strict checkpoint loading. It uses cubic interpolation for the input, argmax for the segmentation, and nearest-neighbor interpolation back to the original slice dimensions. Background is excluded from Dice; both-empty organs are excluded and one-empty organs receive zero. No 3D HD95 is computed in this demo. Published and reproduced 3D metrics are reported separately in the project.

The server binds only to localhost, with `share=False`. Stop it using Ctrl+C. Do not expose medical volumes publicly or commit them, even in notebook outputs, without appropriate permissions.

## Credits

Original model: Chen et al., TransUNet (2021), https://github.com/Beckschen/TransUNet. Use the exact source included in the original data package and retain its LICENSE. The Gradio demo is an additional interface for the academic reproduction.
