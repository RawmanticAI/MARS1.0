"""Load a MARSET *_seg.npz annotation and inspect its instance IDs."""
import argparse
from pathlib import Path

import numpy as np


def load_segmentation(filename):
    """Return the original 2D integer instance map stored under the 'seg' key."""
    with np.load(filename, allow_pickle=False) as data:
        if 'seg' not in data:
            raise ValueError(f"Missing 'seg' array: {filename}")
        segmentation = data['seg']

    if segmentation.ndim != 2 or not np.issubdtype(segmentation.dtype, np.integer):
        raise ValueError(f'Expected a 2D integer instance map: {filename}')
    return segmentation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('filename', type=Path, help='Path to a MARSET *_seg.npz file')
    args = parser.parse_args()
    try:
        segmentation = load_segmentation(args.filename)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    instance_ids = np.unique(segmentation)
    instance_ids = instance_ids[instance_ids > 0]
    print(f'Shape: {segmentation.shape}')
    print(f'Dtype: {segmentation.dtype}')
    print(f'Number of instances: {len(instance_ids)}')
    print(f'Instance IDs: {instance_ids.tolist()}')


if __name__ == '__main__':
    main()
