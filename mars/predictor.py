"""Original-image predictor for MARS with a SAM-style set_image/predict workflow."""
import numpy as np
import torch
from torch.nn import functional as F


class MarsPredictor:
    """Cache one RGB image and predict a mask from positive original-image points.

    predict() returns (masks, probabilities), both [1,H,W] NumPy arrays.
    MARS has a single mask head and no mask quality score. All labels must be 1.
    Select preprocessing='project' (default) or 'sam' to match the weights.
    """
    def __init__(self, model, *, preprocessing='project'):
        if preprocessing not in {'project', 'sam'}:
            raise ValueError("preprocessing must be 'project' or 'sam'.")
        self.model = model
        self.preprocessing = preprocessing
        size = tuple(model.prompt_encoder.native.input_image_size)
        if len(size) != 2 or size[0] != size[1]:
            raise ValueError('MarsPredictor requires a square model input canvas.')
        self.canvas_size = size[0]
        self.reset_image()

    @property
    def device(self):
        return next(self.model.parameters()).device

    def reset_image(self):
        self.features = None
        self.original_size = None
        self.input_size = None
        self.is_image_set = False

    def _check_eval(self):
        if self.model.training:
            raise RuntimeError('Call model.eval() before using MarsPredictor.')

    @torch.no_grad()
    def set_image(self, image, image_format='RGB'):
        """Encode an HWC uint8 image. RGB is default; BGR is also accepted."""
        self.reset_image()
        self._check_eval()
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
                or image.ndim != 3 or image.shape[2] != 3
                or image.shape[0] < 1 or image.shape[1] < 1):
            raise ValueError('image must be a nonempty HWC uint8 array with three channels.')
        if image_format not in {'RGB', 'BGR'}:
            raise ValueError("image_format must be 'RGB' or 'BGR'.")
        if image_format == 'BGR':
            image = np.ascontiguousarray(image[..., ::-1])
        h, w = image.shape[:2]
        scale = self.canvas_size / max(h, w)
        if self.preprocessing == 'project':
            import cv2
            new_h, new_w = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
            resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            canvas = np.full((self.canvas_size, self.canvas_size, 3), 128, dtype=np.uint8)
            canvas[:new_h, :new_w] = resized
            normalized = canvas.astype(np.float32) / 255.
            normalized = ((normalized - np.array([.485, .456, .406], dtype=np.float32)) /
                          np.array([.229, .224, .225], dtype=np.float32))
        else:
            from PIL import Image
            new_h, new_w = max(1, int(h * scale + .5)), max(1, int(w * scale + .5))
            resized = np.array(Image.fromarray(image).resize((new_w, new_h), Image.Resampling.BILINEAR))
            normalized = np.zeros((self.canvas_size, self.canvas_size, 3), dtype=np.float32)
            normalized[:new_h, :new_w] = ((resized.astype(np.float32) -
                np.array([123.675, 116.28, 103.53], dtype=np.float32)) /
                np.array([58.395, 57.12, 57.375], dtype=np.float32))
        tensor = torch.from_numpy(normalized).permute(2, 0, 1).contiguous().unsqueeze(0)
        tensor = tensor.to(device=self.device, dtype=next(self.model.parameters()).dtype)
        features = self.model.encode_images(tensor)
        self.features = features
        self.original_size, self.input_size = (h, w), (new_h, new_w)
        self.is_image_set = True

    def transform_points(self, point_coords):
        """Map positive (x,y) pixel coordinates from the original image to the canvas."""
        if not self.is_image_set:
            raise RuntimeError('Call set_image(image) before predicting masks.')
        try:
            coords = np.array(point_coords, dtype=np.float32, copy=True)
        except (ValueError, TypeError) as error:
            raise ValueError('point_coords must be a finite [K,2] numeric array.') from error
        if coords.ndim != 2 or coords.shape[1] != 2 or coords.shape[0] < 1 or not np.isfinite(coords).all():
            raise ValueError('point_coords must have shape [K,2] with at least one finite (x,y) point.')
        h, w = self.original_size
        if (np.any(coords < 0) or np.any(coords[:, 0] > w - 1) or np.any(coords[:, 1] > h - 1)):
            raise ValueError('point_coords must lie inside the original image.')
        new_h, new_w = self.input_size
        coords *= np.array([new_w / w, new_h / h], dtype=np.float32)
        # Downsampled border coordinates may exceed the last pixel center.
        coords[:, 0] = coords[:, 0].clip(0, new_w - 1)
        coords[:, 1] = coords[:, 1].clip(0, new_h - 1)
        return coords

    @torch.no_grad()
    def predict(self, point_coords, point_labels=None, *, mask_threshold=.5):
        """Return one original-size binary mask and foreground probability map.

        point_labels may be omitted, or be a [K] array containing only ones.
        A new call reuses cached image features; set_image() switches images.
        """
        self._check_eval()
        coords = self.transform_points(point_coords)
        if point_labels is not None:
            labels = np.asarray(point_labels)
            if labels.shape != (len(coords),) or not np.all(labels == 1):
                raise ValueError('MARS accepts positive points only: point_labels must be [K] and all 1.')
        if not np.isfinite(mask_threshold) or not 0 <= mask_threshold <= 1:
            raise ValueError('mask_threshold must lie in [0,1].')
        if self.features.device != self.device:
            raise RuntimeError('Model device changed; call set_image(image) again.')
        points = torch.as_tensor(coords, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits = self.model.decode_prompts(self.features, points,
                                           image_size=(self.canvas_size, self.canvas_size))
        new_h, new_w = self.input_size
        # Remove padding before resizing logits, then apply sigmoid and threshold.
        logits = F.interpolate(logits[..., :new_h, :new_w].float(), size=self.original_size,
                               mode='bilinear', align_corners=False)
        probabilities = logits[0].sigmoid().cpu().numpy()
        return probabilities >= mask_threshold, probabilities
