"""Construct the paper model without constructing any SAM mask decoder."""
from functools import partial
from pathlib import Path

import torch
from torch import nn

from .dpt import DPTHead
from .model import MARS
from .thirdparty.sam.image_encoder import ImageEncoderViT
from .thirdparty.sam.prompt_encoder import PromptEncoder
from .thirdparty.vit.attention import MemEffAttention
from .thirdparty.vit.block import Block


def _load(path, *, weights_only=True):
    try:
        return torch.load(Path(path), map_location='cpu', weights_only=weights_only, mmap=True)
    except RuntimeError as error:
        # Older torch.save formats cannot be memory-mapped.
        if 'mmap can only be used' not in str(error):
            raise
        return torch.load(Path(path), map_location='cpu', weights_only=weights_only)


def _backbone():
    backbone = nn.Module()
    norm = partial(nn.LayerNorm, eps=1e-6)
    backbone.blocks = nn.ModuleList([
        Block(1024, 16, mlp_ratio=4, qkv_bias=True, proj_bias=True, ffn_bias=True,
              norm_layer=norm, init_values=1., attn_class=MemEffAttention)
        for _ in range(24)
    ])
    backbone.norm = norm(1024)
    backbone.cls_token = nn.Parameter(torch.zeros(1, 1, 1024))
    return backbone


def _architecture():
    encoder = ImageEncoderViT(
        depth=32, embed_dim=1280, img_size=1024, mlp_ratio=4,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), num_heads=16,
        patch_size=16, qkv_bias=True, use_rel_pos=True,
        global_attn_indexes=(7, 15, 23, 31), window_size=14, out_chans=256)
    native = PromptEncoder(embed_dim=256, image_embedding_size=(64, 64),
                           input_image_size=(1024, 1024), mask_in_chans=16)
    head = DPTHead(1024, features=256, out_channels=[256, 512, 1024, 1024])
    # Predict unrestricted mask logits, retaining legacy output_conv2 parameter keys.
    head.scratch.output_conv2[3] = nn.Identity()
    return MARS(encoder, native, _backbone(), head)


def build_mars(*, checkpoint=None, device='cpu', trusted_checkpoint=False):
    """Construct the frozen paper model and optionally load complete MARS weights.

    A complete checkpoint is memory-mapped into a meta skeleton before transfer
    to the selected device, avoiding a second full CPU parameter allocation.
    With no checkpoint, random parameters are for architecture inspection only.
    """
    if checkpoint is None:
        model = _architecture()
    else:
        with torch.device('meta'):
            model = _architecture()
        load_mars_checkpoint(model, checkpoint, trusted=trusted_checkpoint, assign=True)
    return model.to(device=device, dtype=torch.float32).requires_grad_(False).eval()


def load_mars_checkpoint(model, path, *, trusted=False, assign=False):
    """Strictly load a complete MARS state_dict, optionally from a legacy run.

    Legacy checkpoints containing NumPy RNG metadata require trusted=True.
    Incompatible ablation, DINOv3 and two-channel heads fail instead of migrating.
    """
    payload = _load(path, weights_only=not trusted)
    if not isinstance(payload, dict):
        raise ValueError('Expected a state_dict or a checkpoint dictionary.')
    config = payload.get('config', {})
    if isinstance(config, dict):
        settings = config.get('model', {})
        required = dict(sam_model_type='vit_h', dpt_encoder='vitl',
                        frozen_image_encoder='sam', quarter_fusion='convnext',
                        quarter_architecture='dpt_multiscale', quarter_fusion_channels=128,
                        quarter_injection='replace', image_token_offset=1., prompt_token_offset=2.)
        for key, expected in required.items():
            if key in settings and settings[key] != expected:
                raise ValueError(f'Checkpoint is incompatible with MARS: {key}={settings[key]!r}, expected {expected!r}.')
        if 'layers' in settings and tuple(settings['layers']) != tuple(model.prompt_encoder.layers):
            raise ValueError('Checkpoint ViT output layers differ from the constructed model.')
        training = config.get('training_args', {})
        for key, expected in dict(decoder_architecture='native_visual_dpt',
                                  native_dpt_projection_mode='fusion_direct').items():
            if key in training and training[key] != expected:
                raise ValueError(f'Checkpoint is incompatible with MARS: {key}={training[key]!r}.')
    state = payload.get('model', payload.get('state_dict', payload))
    if not isinstance(state, dict):
        raise ValueError('Checkpoint model entry must be a state_dict.')
    model.load_state_dict(state, strict=True, assign=assign)
    return model.requires_grad_(False).eval()
