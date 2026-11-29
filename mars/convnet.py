import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


def interp(x, dest):
    if x.shape[2:] == dest.shape[2:]:
        return x
    interp_args = {'mode': 'bilinear', 'align_corners': False}
    return F.interpolate(x, dest.shape[2:], **interp_args)


def get_norm_layer(channels, norm_type='batch'):
    if norm_type == 'batch':
        norm_layer = nn.BatchNorm2d(channels)
    elif norm_type == 'instance':
        norm_layer = nn.InstanceNorm2d(channels)
    elif norm_type == 'group':
        assert (channels % 8 == 0), channels
        num_groups = channels // 8
        norm_layer = nn.GroupNorm(num_groups, channels)
    elif norm_type == 'none':
        norm_layer = nn.Identity()
    else:
        raise NotImplementedError('normalization layer [%s] is not found' % norm_type)
    return norm_layer


class Conv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, norm='batch'):
        super(Conv, self).__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding=(kernel_size - 1) // 2, bias=False),
            get_norm_layer(out_channels, norm_type=norm),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layer(x)


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, norm='batch', init_value=1.0):
        super(ResBlock, self).__init__()
        self.conv = nn.Sequential(
            get_norm_layer(in_channels, norm_type=norm),
            nn.GELU(approximate='none'),
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=kernel_size//2, bias=True),
            get_norm_layer(out_channels, norm_type=norm),
            nn.GELU(approximate='none'),
            nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, padding=kernel_size//2, bias=True),
        )

        self.gamma = nn.Parameter(init_value * torch.ones(out_channels), requires_grad=True) if init_value > 0 else None

        if (in_channels != out_channels) or (stride > 1):
            self.shortcut_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0, bias=True)
        else:
            self.shortcut_conv = nn.Identity()

    def forward(self, x):
        conv = self.conv(x)
        if self.gamma is not None:
            conv = conv * self.gamma[None, :, None, None]
        out = self.shortcut_conv(x) + conv

        return out


class ConvNet(nn.Module):

    def __init__(self, in_dim=3, out_dim=96, norm='batch', *, pretrained=False):
        super(ConvNet, self).__init__()
        target_device = torch.empty(0).device
        # timm reads scalar schedules during initialization, which needs CPU
        # tensors even when the surrounding MARS skeleton is built on meta.
        with torch.device('cpu'):
            model = timm.create_model(
                'convnext_small.fb_in22k',
                pretrained=pretrained,
                num_classes=0,
            )
        chans = [96, 192, 384, 768]
        self.stem = nn.Sequential(
            nn.Conv2d(in_dim, 32, kernel_size=7, stride=2, padding=3, bias=False),
            get_norm_layer(32, norm_type=norm),
            nn.ReLU(inplace=True),
            ResBlock(32, chans[0], kernel_size=3, stride=2, norm=norm),
            ResBlock(chans[0], chans[0], norm=norm),
        )
        self.stages = model.stages.to(target_device)

        self.d_out = [out_dim, out_dim*2, out_dim*4]

        self.out16 = nn.Sequential(
            Conv(chans[2] + chans[3], self.d_out[2], norm=norm),
            ResBlock(self.d_out[2], self.d_out[2], norm=norm),
        )
        self.out8 = nn.Sequential(
            Conv(chans[1] + self.d_out[2], self.d_out[1], norm=norm),
            ResBlock(self.d_out[1], self.d_out[1], norm=norm),
        )
        self.out4 = nn.Sequential(
            Conv(chans[0]+self.d_out[1], self.d_out[0], norm=norm),
            ResBlock(self.d_out[0], self.d_out[0], norm=norm),
            ResBlock(self.d_out[0], self.d_out[0], norm=norm),
        )

    def forward(self, x):
        x = self.stem(x)
        x4 = self.stages[0](x)
        x8 = self.stages[1](x4)
        x16 = self.stages[2](x8)
        x32 = self.stages[3](x16)

        out16 = self.out16(torch.cat([x16, interp(x32, x16)], dim=1))
        out8 = self.out8(torch.cat([x8, interp(out16, x8)], dim=1))
        out4 = self.out4(torch.cat([x4, interp(out8, x4)], dim=1))

        return out4


class FusionNet(nn.Module):
    def __init__(self, conv_dim, vit_dim, out_dim):
        super(FusionNet, self).__init__()
        self.layer = nn.Sequential(
            Conv(conv_dim+vit_dim, out_dim, norm='batch'),
            nn.Conv2d(out_dim, out_dim, kernel_size=3, stride=1, padding=1, bias=True),
        )

    def forward(self, x_conv, x_vit):
        return self.layer(torch.cat([x_conv, x_vit], dim=1))
