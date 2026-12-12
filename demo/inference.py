"""Inference on the preprocessed Synapse H5 test slices (not clinical input)."""
from pathlib import Path
import copy
import json
import sys
import time

import h5py
import numpy as np
import torch
from scipy.ndimage import zoom

ORGANS = ["Background", "Aorta", "Gallbladder", "Left kidney", "Right kidney",
          "Liver", "Pancreas", "Spleen", "Stomach"]
PALETTE = np.array([[0,0,0], [45,100,255], [45,210,90], [240,70,70],
                    [30,220,230], [220,55,200], [245,220,40], [255,155,30],
                    [255,255,255]], dtype=np.uint8)


def find_cases(folder):
    cases = {}
    for path in sorted(Path(folder).glob('*.h5')):
        name = path.name.removesuffix('.h5').removesuffix('.npy')
        if name in cases:
            raise ValueError(f'Duplicate case: {name}')
        cases[name] = path
    if not cases:
        raise FileNotFoundError(f'No H5 test volumes in {folder}')
    return cases


def volume_shape(path):
    with h5py.File(path, 'r') as f:
        shape = f['image'].shape
        if len(shape) != 3 or shape != f['label'].shape or min(shape) < 1:
            raise ValueError(f'Expected aligned nonempty [Z,H,W] image and label: {path}')
    return shape


def read_slice(path, index):
    shape = volume_shape(path)
    index = int(index)
    if not 0 <= index < shape[0]:
        raise ValueError(f'Slice index must be in 0..{shape[0]-1}')
    with h5py.File(path, 'r') as f:
        image = f['image'][index].astype(np.float32)
        label = f['label'][index]
    if not np.isfinite(image).all() or not np.isin(label, np.arange(9)).all():
        raise ValueError('Invalid image or label values for the Synapse demo')
    return image, label.astype(np.uint8)


def load_model(source, weights, config_path, device):
    source, weights, config_path = map(Path, (source, weights, config_path))
    if not (source / 'networks/vit_seg_modeling.py').is_file():
        raise FileNotFoundError(f'Missing official architecture in {source}/networks')
    if not weights.is_file():
        raise FileNotFoundError(f'Missing trained model: {weights}')
    if not config_path.is_file():
        raise FileNotFoundError(f'Missing training config: {config_path}')
    cfg = json.loads(config_path.read_text(encoding='utf-8'))
    expected = {'model': 'R50-ViT-B_16', 'img_size': 224, 'patch_size': 16,
                'num_classes': 9, 'n_skip': 3}
    for name, value in expected.items():
        if cfg.get(name) != value:
            raise ValueError(f'Unexpected training configuration: {name}={cfg.get(name)!r}; expected {value!r}')
    sys.path.insert(0, str(source.resolve()))
    from networks.vit_seg_modeling import VisionTransformer, CONFIGS
    config = copy.deepcopy(CONFIGS[cfg['model']])
    config.n_classes = cfg['num_classes']
    config.n_skip = cfg['n_skip']
    size = cfg['img_size']
    config.patches.grid = (size // cfg['patch_size'],) * 2
    model = VisionTransformer(config, img_size=size, num_classes=cfg['num_classes'])
    state = torch.load(weights, map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    del state
    model.to(device).eval()
    print(f'Model loaded: {sum(p.numel() for p in model.parameters()):,} parameters on {device}')
    return model, size


def predict_slice(model, image, device, size=224):
    """Same slice interpolation as official utils.py; device-agnostic."""
    h, w = image.shape
    start = time.perf_counter()
    x = image if (h, w) == (size, size) else zoom(image, (size/h, size/w), order=3)
    tensor = torch.from_numpy(np.ascontiguousarray(x)).float()[None, None].to(device)
    with torch.inference_mode():
        # Argmax of logits equals argmax of softmax for finite logits.
        logits = model(tensor)
        mask = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
    if (h, w) != (size, size):
        mask = zoom(mask, (h/size, w/size), order=0)
    if mask.shape != image.shape:
        raise RuntimeError('Unexpected prediction shape')
    return mask, time.perf_counter() - start


def grayscale_rgb(image):
    # Synapse H5 data are already normalized. Clip for visualization only.
    gray = np.rint(np.clip(image, 0, 1)*255).astype(np.uint8)
    return np.repeat(gray[..., None], 3, axis=2)


def overlay(image_rgb, prediction, alpha=0.45):
    out = image_rgb.copy()
    fg = prediction != 0
    out[fg] = np.rint((1-alpha)*image_rgb[fg] + alpha*PALETTE[prediction[fg]]).astype(np.uint8)
    return out


def slice_dice(pred, gt):
    """Exclude both-empty organs; one empty mask scores zero. No background."""
    rows, scores = [], []
    for i in range(1, 9):
        p, g = pred == i, gt == i
        a, b = int(p.sum()), int(g.sum())
        if a+b == 0:
            value = None
            status = 'Both absent — excluded'
        else:
            value = 100 * 2 * np.count_nonzero(p & g) / (a+b)
            scores.append(value)
            status = 'Both present' if a and b else ('False positive' if a else 'False negative')
        rows.append([ORGANS[i], 'N/A' if value is None else f'{value:.2f}%', status])
    return rows, (float(np.mean(scores)) if scores else None)
