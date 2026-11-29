"""DPT upsampling path of the MARS feature fusion network."""
from torch import nn

class DPTMultiScaleUpsampler(nn.Module):
    """One SAM feature -> DPT's four scale branches -> stride-4 features.

    Reuses the actual DPTHead modules; excludes prediction layers and keeps the
    final fusion at the requested stride-4 size instead of upsampling to stride 2.
    """
    def __init__(self, in_channels, channels):
        super().__init__()
        from .dpt import DPTHead
        head = DPTHead(in_channels, features=channels, out_channels=[channels] * 4)
        self.projects = head.projects
        self.resize_layers = head.resize_layers
        self.scratch = head.scratch
        del self.scratch.output_conv2
        # The coarsest fusion has no skip input; do not register unused weights.
        self.scratch.refinenet4.resConfUnit1 = nn.Identity()
        self.output = nn.Conv2d(channels // 2, channels, 1)

    def forward(self, x):
        target = (x.shape[-2] * 4, x.shape[-1] * 4)
        layers = [getattr(self.scratch, f'layer{i+1}_rn')(resize(project(x)))
                  for i, (project, resize) in enumerate(zip(self.projects, self.resize_layers))]
        a, b, c, d = layers
        path = self.scratch.refinenet4(d, size=c.shape[-2:])
        path = self.scratch.refinenet3(path, c, size=b.shape[-2:])
        path = self.scratch.refinenet2(path, b, size=a.shape[-2:])
        path = self.scratch.refinenet1(path, a, size=target)
        return self.output(self.scratch.output_conv1(path))

