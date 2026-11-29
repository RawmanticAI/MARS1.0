"""Frozen SAM -> DPT/ConvNeXt fusion -> visual prompts -> joint ViT -> DPT."""
import torch
from torch import nn
from torch.nn import functional as F

from .convnet import ConvNet, FusionNet
from .tokens import NativeVisualDPTEncoder
from .upsample import DPTMultiScaleUpsampler


class FrozenSAMImageEncoder(nn.Module):
    def __init__(self, image_encoder):
        super().__init__()
        self.image_encoder = image_encoder.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    def forward(self, image):
        output = self.image_encoder(image)
        return output[0] if isinstance(output, tuple) else output


class FeatureFusion(nn.Module):
    """Stride-16 SAM and RGB features fused into a 128-channel stride-4 map."""
    def __init__(self, sam_channels, embed_dim):
        super().__init__()
        self.sam_upsample = DPTMultiScaleUpsampler(sam_channels, 128)
        self.image_conv = ConvNet(out_dim=96)
        self.merge = FusionNet(96, 128, 128)
        self.patch_embed = nn.Conv2d(128, embed_dim, 4, stride=4)

    def quarter_features(self, image, sam_features):
        h, w = image.shape[-2:]
        if h % 16 or w % 16 or sam_features.shape[-2:] != (h // 16, w // 16):
            raise ValueError('MARS requires stride-16 SAM features and image dimensions divisible by 16.')
        return self.merge(self.image_conv(image), self.sam_upsample(sam_features))


class MARS(nn.Module):
    """Single-mask MARS model. Inputs are normalized RGB and positive (x,y) points.

    forward() returns mask logits; predict() returns foreground probabilities.
    Parameter names match the legacy fusion_direct + convnext implementation.
    """
    def __init__(self, image_encoder, native_prompt_encoder, backbone, dpt_head, *,
                 layers=(4, 11, 17, 23), sam_channels=256,
                 image_token_offset=1., prompt_token_offset=2.):
        super().__init__()
        self.sam_encoder = FrozenSAMImageEncoder(image_encoder)
        self.quarter_fusion = FeatureFusion(sam_channels, backbone.cls_token.shape[-1])
        self.prompt_encoder = NativeVisualDPTEncoder(
            native_prompt_encoder, backbone, layers=layers,
            image_token_offset=image_token_offset, prompt_token_offset=prompt_token_offset)
        self.dpt_head = dpt_head

    def encode_images(self, image):
        if image.ndim != 4 or image.shape[1] != 3 or not image.is_floating_point():
            raise ValueError('image must be normalized floating-point RGB [B,3,H,W].')
        expected = tuple(self.prompt_encoder.native.input_image_size)
        if image.shape[0] < 1 or tuple(image.shape[-2:]) != expected:
            raise ValueError(f'image must have nonempty batch and spatial size {expected}.')
        raw = self.sam_encoder(image)
        fused = self.quarter_fusion.quarter_features(image, raw)
        projected = self.quarter_fusion.patch_embed(fused)
        # A single tensor retains both image tokens and the high-resolution prompt map.
        return torch.cat((projected, F.pixel_unshuffle(fused, 4)), dim=1)

    def decode_prompts(self, features, points_xy, *, image_size=None, visual_scale=1.):
        image_size = tuple(image_size or self.prompt_encoder.native.input_image_size)
        if points_xy.ndim == 2:
            points_xy = points_xy.unsqueeze(0)
        if (points_xy.ndim != 3 or points_xy.shape[0] != features.shape[0]
                or points_xy.shape[-1] != 2 or points_xy.shape[1] < 1):
            raise ValueError('points_xy must be [B,K,2] with at least one positive point; [K,2] requires B=1.')
        if not torch.isfinite(points_xy).all():
            raise ValueError('points_xy must be finite pixel coordinates.')
        h, w = image_size
        if ((points_xy[..., 0] < 0).any() or (points_xy[..., 0] > w - 1).any()
                or (points_xy[..., 1] < 0).any() or (points_xy[..., 1] > h - 1).any()):
            raise ValueError('points_xy must lie inside the input image.')
        points_xy = points_xy.to(device=features.device, dtype=torch.float32)
        outputs, grid = self.prompt_encoder(features, points_xy,
                                            image_size=image_size, visual_scale=visual_scale)
        logits = self.dpt_head(outputs, *grid)
        if logits.ndim != 4 or logits.shape[1] != 1:
            raise ValueError('MARS requires a single-channel mask head.')
        return F.interpolate(logits, size=image_size, mode='bilinear', align_corners=False)

    def forward(self, image, points_xy):
        return self.decode_prompts(self.encode_images(image), points_xy, image_size=image.shape[-2:])

    @torch.no_grad()
    def predict(self, image, points_xy):
        if self.training:
            raise RuntimeError('Call model.eval() before predict().')
        return self(image, points_xy).sigmoid()
