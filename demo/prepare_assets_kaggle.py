"""Run in a separate CPU Kaggle notebook with dataset + training output attached.
Creates a local-only archive. Never commit the resulting assets to GitHub.
"""
from pathlib import Path
import zipfile

INPUT = Path('/kaggle/input')
SOURCE = INPUT / 'datasets/mohammedelmakhloufi/transunet-synapse/project_TransUNet'
if not SOURCE.is_dir():
    SOURCE = next(p for p in INPUT.rglob('project_TransUNet') if (p/'TransUNet').is_dir())
CODE = SOURCE/'TransUNet'
TEST = SOURCE/'data/Synapse/test_vol_h5'
WEIGHTS = next(INPUT.rglob('transunet_synapse.pth'))
CONFIG = WEIGHTS.parent/'config.json'
# Three cases are enough for the presentation. Add more only if needed.
CASES = ['case0022', 'case0001', 'case0003']
volumes = []
for name in CASES:
    matches = list(TEST.glob(name + '*.h5'))
    assert len(matches) == 1, (name, matches)
    volumes.append(matches[0])
assert CONFIG.is_file()
assert (CODE/'networks/vit_seg_modeling.py').is_file()

archive = Path('/kaggle/working/transunet_demo_assets.zip')
with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as z:
    z.write(WEIGHTS, 'weights/transunet_synapse.pth')
    z.write(CONFIG, 'weights/config.json')
    for p in volumes:
        z.write(p, 'data/test_vol_h5/' + p.name)
    # Exact code supplied in the Kaggle dataset; no training data or pretrained NPZ.
    for p in CODE.rglob('*'):
        if p.is_file() and (p.suffix in {'.py','.txt','.md'} or p.name == 'LICENSE'):
            z.write(p, 'src/' + p.relative_to(CODE).as_posix())
print('Archive:', archive)
print('Size (MiB):', round(archive.stat().st_size/1024**2, 2))
print('Download locally only; do not publish the data archive.')
