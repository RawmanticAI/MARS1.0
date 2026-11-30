# MARS: Segment Anything via Correspondence Matching

[Yufei Deng](https://dyfffffer.github.io/), [Youmin Zhang](https://youmi-zym.github.io/), Junchao Yuan, Chenyang Fu, Yuchen Wan, [Rong Xiao](https://ai.scu.edu.cn/info/1238/1163.htm), [Fabio Tosi](https://fabiotosi92.github.io/), [Matteo Poggi](https://mattpoggi.github.io/)

Sichuan University 路 RAWMANTIC 路 Tianjin University 路 University of Electronic Science and Technology of China 路 University of Bologna

[[Project Page](https://dyfffffer.github.io/mars/)] [[Demo](https://mars.raw3d.xyz/)] [[Model Checkpoint](https://huggingface.co/RawmanticAI/MARS1.0)] [[Dataset](https://github.com/Rawmantic/Dataset3D)] [[Official Website](https://raw3d.xyz/)] [[Citation](#citation)]

![Visual comparison of SAM, HQ-SAM, and MARS](assets/teaser.png)

**MARS** is a promptable image segmentation model that turns positive point prompts into **visual correspondences**. Rather than using a point only as a location, MARS pairs its position with image features sampled at that location. A ViT jointly processes these visual prompts and image tokens, and a DPT head decodes the resulting features into an object mask. A frozen SAM image encoder supplies image features, while a convolutional feature-fusion branch preserves local RGB detail.

MARS is trained on **MARSET**, a synthetic segmentation dataset with **1.04 million high-resolution images** and **34.33 million image鈥搈ask pairs**. Rendered images and masks are aligned at the pixel level, providing supervision for detailed boundaries, thin foreground structures, and interior openings. The project page shows how changing training data affects the predicted masks, alongside zero-shot, cross-domain, and one-shot evaluations.

### Highlights

- **Appearance-aware point prompts.** Use the visual evidence at positive points to identify the target across the image.
- **Fine-grained mask prediction.** Combine local RGB detail with correspondence matching to recover object parts and preserve background gaps.
- **Evaluation beyond generic objects.** The paper evaluates MARS on COCO 2017, COCONut-S, LVIS v1, and HQSeg-44K, as well as specialized domains and one-shot PerSeg segmentation.
- **Practical inference interfaces.** This release includes a Python predictor, a command-line interface, an interactive notebook, and optional ONNX export.

The interfaces below predict one target object from one or more positive points inside that object. See the [project page](https://dyfffffer.github.io/mars/) for the method, qualitative comparisons, and evaluation results.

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

[Dataset repository](https://github.com/Rawmantic/Dataset3D)

See the dataset repository for details and download instructions. The dataset is not required for single-image prediction.

### Load MARSET Annotations

Each MARSET `*_seg.npz` annotation stores a 2D integer instance map under the `seg` key. Zero is background; positive IDs identify separate object instances. The loader preserves the original shape, dtype, and IDs, including IDs greater than 255.

From the project root, inspect an annotation with:

```bash
python -m scripts.load_marset path/to/00000000_seg.npz
```

The command prints the image dimensions, integer dtype, instance count, and positive instance IDs. It only requires NumPy and does not load the model or use a GPU.

To read the instance map in Python:

```python
import numpy as np
from scripts.load_marset import load_segmentation

segmentation = load_segmentation("path/to/00000000_seg.npz")
instance_ids = np.unique(segmentation)
instance_ids = instance_ids[instance_ids > 0]
if len(instance_ids) > 0:
    mask = segmentation == instance_ids[0]
```

Select the ID of your target object to obtain its binary mask. Keep the instance map in its original integer dtype; converting it to `uint8` can change IDs greater than 255.

## License

MARS code is released under the [Apache License 2.0](LICENSE). Third-party components retain their respective licenses.

## Acknowledgement

We thank the authors and maintainers of [Segment Anything (SAM)](https://github.com/facebookresearch/segment-anything), [DINOv3](https://github.com/facebookresearch/dinov3), [DPT](https://github.com/isl-org/DPT), and [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) for making their research and implementations publicly available. We also thank the creators of the datasets used in our evaluations for supporting reproducible segmentation research.

## Citation

If you use MARS in your research, please reference the project with the following BibTeX entry. Dataset-specific citation information is available in the [dataset repository](https://github.com/Rawmantic/Dataset3D).

```bibtex
@misc{deng_mars,
  title = {MARS: Segment Anything via Correspondence Matching},
  author = {Deng, Yufei and Zhang, Youmin and Yuan, Junchao and Fu, Chenyang and Wan, Yuchen and Xiao, Rong and Tosi, Fabio and Poggi, Matteo},
  url = {https://dyfffffer.github.io/mars/},
  note = {Manuscript}
}
```

