"""Export MARS encoder.onnx and decoder.onnx with external weight data."""
import argparse
from pathlib import Path
import json

import torch
from mars import build_mars
from mars.onnx import export_onnx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = build_mars(checkpoint=args.checkpoint, device=args.device)
    export_onnx(model, args.output)
    (args.output / 'model.json').write_text(json.dumps({
        'opset': 17, 'preprocessing': 'project', 'image_shape': [1,3,1024,1024],
        'feature_shape': [1,3072,64,64], 'points_shape': [1,'num_points',2],
        'output': 'logits [1,1,1024,1024]',
    }, indent=2), encoding='utf-8')
    print('Export complete. Keep ONNX files and their external data files together.')


if __name__ == '__main__':
    main()
