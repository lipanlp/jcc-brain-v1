"""经CoreGraphics从已人工核对的原图生成回合条模板，不生成或改写参考答案。"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from jccbrain.vision.eye.capture import load_image  # noqa: E402
from jccbrain.vision.eye.phase import TEMPLATES, patch, vector  # noqa: E402

SOURCES = [('augment', '0021.jpg', 1), ('pvp', '0021.jpg', 2),
           ('carousel', '0021.jpg', 3), ('pve', '0021.jpg', 6), ('pve', '0000.jpg', 6)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--samples', type=Path, default=(Path(__file__).resolve().parents[1] / 'game-eye/samples'))
    ap.add_argument('--output', type=Path, default=TEMPLATES)
    args = ap.parse_args()
    cursor = vector(patch(load_image(args.samples / '0021.jpg'), 0, True), True)
    icons = np.stack([vector(patch(load_image(args.samples / file), index)) for _, file, index in SOURCES])
    np.savez_compressed(args.output, cursor=cursor, icons=icons,
                        names=np.array([name for name, _, _ in SOURCES]))
    print(args.output)


if __name__ == '__main__':
    main()
