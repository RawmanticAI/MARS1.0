"""MARS visual prompts and joint image/prompt ViT interaction."""
import torch
from torch import nn
from torch.nn import functional as F
from .sampling import sample_prompt_features

class NativeVisualDPTEncoder(nn.Module):
    def __init__(self, native, backbone, *, layers,
                 image_token_offset=0., prompt_token_offset=0.):
        super().__init__()
        self.native = native.requires_grad_(False)
        self.blocks = backbone.blocks
        self.norm = backbone.norm
        # Match raw PromptVitsEncoder's decoder conventions, including zero CLS.
        self.cls_token = nn.Parameter(torch.zeros_like(backbone.cls_token))
        self.embed_dim = self.cls_token.shape[-1]
        self.image_token_offset = float(image_token_offset)
        self.prompt_token_offset = float(prompt_token_offset)
        self.position_adapter = nn.Linear(native.embed_dim, self.embed_dim, bias=False)
        self.native_content_adapter = nn.Linear(native.embed_dim, self.embed_dim, bias=False)
        self.visual_adapter = nn.Linear(128, self.embed_dim, bias=False)
        self.layers = tuple(layers)  # ONE-based, matching the existing raw decoder.
        if (len(self.layers) != 4 or tuple(sorted(set(self.layers))) != self.layers
                or self.layers[0] < 1 or self.layers[-1] > len(self.blocks)):
            raise ValueError('DPT requires four increasing, valid one-based block numbers')
    def construct_tokens(self, features, points_xy, *, image_size, visual_scale=1.):
        return self.construct_fused_tokens(features, points_xy, image_size=image_size,
                                           visual_scale=visual_scale)

    def construct_fused_tokens(self, features, points_xy, *, image_size, visual_scale):
        if tuple(image_size) != tuple(self.native.input_image_size):
            raise ValueError('Image grid must match native SAM prompt coordinates')
        points = points_xy.unsqueeze(0) if points_xy.ndim == 2 else points_xy
        labels = torch.ones(points.shape[:2], device=points.device, dtype=torch.long)
        sparse, dense = self.native(points=(points, labels), boxes=None, masks=None)
        point_pe = self.native.pe_layer.forward_with_coords(points + 0.5, image_size)
        point_pe = torch.cat((point_pe, point_pe.new_zeros(
            point_pe.shape[0], sparse.shape[1] - point_pe.shape[1], point_pe.shape[2])), dim=1)
        fused = F.pixel_shuffle(features[:, self.embed_dim:], 4)
        visual = self.visual_adapter(sample_prompt_features(fused, points, image_size=image_size))
        visual = F.pad(visual, (0, 0, 0, sparse.shape[1] - points.shape[1]))
        prompts = (self.native_content_adapter(sparse - point_pe)
                   + self.position_adapter(point_pe) + visual_scale * visual)
        image = features[:, :self.embed_dim].flatten(2).transpose(1, 2)
        image = image + self.native_content_adapter(dense.flatten(2).transpose(1, 2))
        image = image + self.position_adapter(self.native.get_dense_pe().flatten(2).transpose(1, 2))
        return image + self.image_token_offset, prompts + self.prompt_token_offset

    def forward(self, features, points_xy, *, image_size, visual_scale=1.):
        image, prompts = self.construct_tokens(features, points_xy,
                                               image_size=image_size, visual_scale=visual_scale)
        cls = self.cls_token.to(image.dtype).expand(len(image), -1, -1)
        tokens = torch.cat((cls, image, prompts), dim=1)
        outputs = []
        for index, block in enumerate(self.blocks):
            tokens = block(tokens)
            if index + 1 in self.layers:
                outputs.append((self.norm(tokens)[:, 1:1 + image.shape[1]],))
            if index + 1 == self.layers[-1]:
                break
        return outputs, features.shape[-2:]

