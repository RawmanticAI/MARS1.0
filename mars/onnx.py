"""Two ONNX graphs: encode an image once, then decode any positive point set."""
from contextlib import contextmanager
from types import MethodType
import warnings

import torch
from torch import nn
from torch.nn import functional as F

from .thirdparty.vit.attention import Attention


class ImageEncoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        return self.model.encode_images(image)


class PromptDecoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.prompt_encoder = model.prompt_encoder
        self.dpt_head = model.dpt_head
        self.image_size = tuple(model.prompt_encoder.native.input_image_size)

    def forward(self, features, points):
        outputs, grid = self.prompt_encoder(features, points, image_size=self.image_size)
        return F.interpolate(self.dpt_head(outputs, *grid), self.image_size,
                             mode='bilinear', align_corners=False)


def _positive_points(self, points, labels, pad):
    shifted = points + .5
    if pad:
        shifted = torch.cat((shifted, torch.zeros_like(points[:, :1])), dim=1)
    embedded = self.pe_layer.forward_with_coords(shifted, self.input_image_size)
    if not pad:
        return embedded + self.point_embeddings[1].weight
    embedded = embedded[:, :-1] + self.point_embeddings[1].weight
    padding = self.not_a_point_embed.weight[None].expand(points.shape[0], 1, -1)
    return torch.cat((embedded, padding), dim=1)


@contextmanager
def exportable_attention(model):
    """Avoid optional xFormers and boolean prompt indexing only during export."""
    methods = [(block.attn, 'forward', Attention._scaled_dot_product_forward)
               for block in model.prompt_encoder.blocks]
    methods.append((model.prompt_encoder.native, '_embed_points', _positive_points))
    originals = [(module, name, getattr(module, name)) for module, name, _ in methods]
    try:
        for module, name, method in methods:
            setattr(module, name, MethodType(method, module))
        yield
    finally:
        for module, name, original in originals:
            setattr(module, name, original)


def export_onnx(model, output, *, opset=17):
    """Export fixed B=1/spatial size and a dynamic positive-point dimension."""
    from pathlib import Path
    import onnx

    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Use an empty output directory: {output}')
    output.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    height, width = model.prompt_encoder.native.input_image_size
    channels = model.prompt_encoder.embed_dim + 128 * 16
    image = torch.zeros(1, 3, height, width, device=device)
    features = torch.zeros(1, channels, height // 16, width // 16, device=device)
    points = torch.tensor([[[width/4, height/4], [width/2, height/2],
                            [width*.75, height*.75]]], device=device)
    tasks = [
        ('encoder', ImageEncoder(model), (image,), ['image'], ['features'], None),
        ('decoder', PromptDecoder(model), (features, points), ['features', 'points'],
         ['logits'], {'points': {1: 'num_points'}}),
    ]
    with torch.no_grad(), exportable_attention(model):
        for name, module, inputs, input_names, output_names, dynamic in tasks:
            destination = output / f'{name}.onnx'
            print(f'Exporting {destination}', flush=True)
            # Spatial/batch dimensions are deliberately fixed; only K is dynamic.
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', torch.jit.TracerWarning)
                torch.onnx.export(module.eval(), inputs, str(destination), opset_version=opset,
                                  input_names=input_names, output_names=output_names,
                                  dynamic_axes=dynamic, do_constant_folding=True,
                                  dynamo=False, external_data=True)
            # Path-based checking also handles models with external weight files.
            onnx.checker.check_model(str(destination))
    return output
