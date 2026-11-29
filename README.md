# MARS

MARS segments objects from positive point prompts. It combines image features at the selected points with a joint ViT-DPT decoder to predict an object mask.

## Installation

Create and activate a Conda environment:

```bash
conda create -n mars python=3.11 -y
conda activate mars
```

Please follow the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/) to install **PyTorch** and **TorchVision** for your operating system and CUDA environment.

Install MARS from the project root:

```bash
python -m pip install -e .
```

For the interactive notebook, install the optional dependencies:

```bash
python -m pip install -e ".[notebook]"
```

## Model Checkpoint

[MARS 1.0 on Hugging Face](https://huggingface.co/RawmanticAI/MARS1.0)

Save your full MARS checkpoint as `checkpoints/mars1.0.pth`, or specify its actual path in the examples below.

## Getting Started

Choose **one** of the following three options. They are independent ways to run prediction.

### Option 1: Python

Use this interface to integrate MARS into your own program. Provide an RGB image and positive points inside the target object:

```python
import numpy as np
from PIL import Image
from mars import build_mars, MarsPredictor

model = build_mars(checkpoint="checkpoints/mars1.0.pth", device="cuda")
predictor = MarsPredictor(model)
image = np.array(Image.open("examples/images/person.jpg").convert("RGB"))
predictor.set_image(image)

points = np.array([[245, 180], [225, 480], [265, 480]], dtype=np.float32)
masks, _ = predictor.predict(points)
```

Points use `(x, y)` pixel coordinates in the original image. `masks` has shape `[1, H, W]` at the original image size. All points should be inside the same target object. Call `predict()` again to change the points on the same image; call `set_image()` when switching to a new image.

### Option 2: Command Line

Predict an object and save its binary mask:

```bash
python -m scripts.predict --checkpoint checkpoints/mars1.0.pth --image examples/images/person.jpg --points 245 180 225 480 265 480 --output outputs/prediction
```

The result is saved to `outputs/prediction/mask.png`.

### Option 3: Interactive Notebook

The notebook demonstrates single-point and multi-point prediction, mask overlays, and optional mouse input.

Run these commands from the project root, with your MARS environment activated:

```bash
python -m ipykernel install --user --name mars-cuda --display-name "Python (MARS CUDA)"
jupyter lab notebooks/predictor_example.ipynb
```

1. Select **Kernel > Change Kernel > Python (MARS CUDA)** in JupyterLab.
2. In **1. Set the checkpoint and image**, set `CHECKPOINT` to your full MARS checkpoint path. Change `IMAGE_PATH` to use another image.
3. Starting with **0. Import dependencies**, run each code cell in order with **Shift+Enter**.

To enable mouse input, set `ENABLE_CLICK_UI = True` in the optional click-input section. Left-click to add a positive point and right-click to undo the last point.

## ONNX Export

Export an existing MARS checkpoint for deployment with ONNX Runtime. This step is optional for Python and notebook prediction.

From the project root, install the export dependencies and run:

```bash
python -m pip install -e ".[onnx]"
python -m scripts.export_onnx --checkpoint checkpoints/mars1.0.pth --output outputs/onnx
```

Replace `--checkpoint` with your checkpoint path. The output directory must be new or empty.

The export creates `encoder.onnx` for image feature extraction and `decoder.onnx` for point-prompted mask prediction. Keep the exported models and all generated external weight files together when deploying.

## Dataset

MARSET contains high-resolution images with instance-level segmentation annotations. Download information will be added when available. The dataset is not required for single-image prediction.
