"""Predict one image from positive points in original-image pixel coordinates."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from mars import build_mars, MarsPredictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--image', required=True, type=Path)
    parser.add_argument('--points', required=True, type=float, nargs='+', help='x1 y1 x2 y2 ...')
    parser.add_argument('--output', type=Path, default=Path('outputs/prediction'))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if len(args.points) % 2:
        parser.error('--points needs x,y pairs')
    model = build_mars(checkpoint=args.checkpoint, device=args.device)
    predictor = MarsPredictor(model)
    predictor.set_image(np.array(Image.open(args.image).convert('RGB')))
    masks, _ = predictor.predict(np.array(args.points).reshape(-1, 2))
    args.output.mkdir(parents=True, exist_ok=True)
    Image.fromarray(masks[0].astype(np.uint8) * 255).save(args.output / 'mask.png')
    print(f'Saved to {args.output}')


if __name__ == '__main__':
    main()
