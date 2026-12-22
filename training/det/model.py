# ./training/det/model.py
"""Segmentation text detector: MobileNetV3 backbone + FPN + a kernel-probability head.

Input: BGR images in [0, 1], [N, 3, H, W], H and W multiples of 32 (normalization is part of
the model, so the pipeline feeds what it feeds today). Output: the text-kernel probability,
[N, 1, H/stride, W/stride] (stride 2 or 4). See SEG_SHRINK in meikiocr/ocr.py for what a kernel is.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

IMAGENET_MEAN_RGB = (0.485, 0.456, 0.406)
IMAGENET_STD_RGB = (0.229, 0.224, 0.225)


def conv_bn_relu(cin, cout, k=3):
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Backbone(nn.Module):
    """MobileNetV3 features, returning the last map at each of strides 4, 8, 16, 32."""

    def __init__(self, variant="large", pretrained=True):
        super().__init__()
        if variant == "large":
            weights = torchvision.models.MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
            net = torchvision.models.mobilenet_v3_large(weights=weights)
        else:
            weights = torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
            net = torchvision.models.mobilenet_v3_small(weights=weights)
        self.features = net.features
        # find the last layer of each stride with a dummy pass
        with torch.no_grad():
            x, size, taps = torch.zeros(1, 3, 64, 64), 64, {}
            for i, layer in enumerate(self.features):
                x = layer(x)
                taps[size // x.shape[-1]] = (i, x.shape[1])
        self.taps = [taps[s][0] for s in (4, 8, 16, 32)]
        self.channels = [taps[s][1] for s in (4, 8, 16, 32)]

    def forward(self, x):
        out = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self.taps:
                out.append(x)
            if i == self.taps[-1]:
                break
        return out


def sep_conv(cin, cout):
    """Depthwise 3x3 + pointwise 1x1: a 3x3 receptive field at a fraction of a full conv's cost."""
    return nn.Sequential(nn.Conv2d(cin, cin, 3, padding=1, groups=cin, bias=False), nn.BatchNorm2d(cin),
                         nn.ReLU(inplace=True), nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout),
                         nn.ReLU(inplace=True))


class TextDetector(nn.Module):
    """Backbone, a light FPN (1x1 laterals summed top-down; the stride-4 level carries every scale), and a
    depthwise-separable head. Dense 3x3 convs at stride 4 cost more than the whole small backbone on a CPU. `fine` is
    the width at stride 4, by far the most expensive level; narrower than `neck`, the coarser levels are projected to it."""

    def __init__(self, variant="large", stride=2, neck=64, pretrained=True, fine=None):
        super().__init__()
        assert stride in (2, 4)
        self.stride = stride
        self.backbone = Backbone(variant, pretrained)
        fine = fine or neck
        self.lateral = nn.ModuleList(nn.Conv2d(c, neck if i else fine, 1) for i, c in enumerate(self.backbone.channels))
        self.slim = nn.Conv2d(neck, fine, 1) if fine != neck else nn.Identity()
        self.head = nn.Sequential(sep_conv(fine, fine), sep_conv(fine, 32))
        if stride == 2:
            self.up = nn.Sequential(nn.ConvTranspose2d(32, 16, 2, stride=2, bias=False), nn.BatchNorm2d(16),
                                    nn.ReLU(inplace=True))
            self.out = nn.Conv2d(16, 1, 1)
        else:
            self.up = nn.Identity()
            self.out = nn.Conv2d(32, 1, 1)
        # BGR [0,1] -> normalized RGB, folded into the graph
        mean = torch.tensor(IMAGENET_MEAN_RGB[::-1]).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD_RGB[::-1]).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        nn.init.constant_(self.out.bias, -4.0)  # start near "no text" (most pixels aren't)

    def logits(self, x):
        x = (x - self.mean) / self.std
        x = x.flip(1)  # BGR -> RGB
        feats = self.backbone(x)
        p = self.lateral[-1](feats[-1])
        for i in range(len(feats) - 2, -1, -1):  # top-down: each level adds the coarser one
            p = p if i else self.slim(p)
            p = self.lateral[i](feats[i]) + F.interpolate(p, size=feats[i].shape[-2:], mode="nearest")
        return self.out(self.up(self.head(p)))

    def forward(self, x):
        return torch.sigmoid(self.logits(x))


def slim_state(state, fine):
    """The weights of a TextDetector with equal `neck` and `fine`, cut down to `fine` channels at stride 4: a starting
    point for training the narrower model. Each level keeps the channels whose weights the next layer uses most."""
    s = dict(state)
    size = lambda w, dim: w.abs().sum([d for d in range(w.dim()) if d != dim])  # noqa: E731
    a = size(s["head.0.3.weight"], 1) * s["head.0.1.weight"].abs()  # into the first pointwise convolution
    b = size(s["head.1.3.weight"], 1) * s["head.1.1.weight"].abs()  # into the second
    a, b = (x.topk(fine).indices.sort().values for x in (a, b))
    neck = s["lateral.0.weight"].shape[0]
    s["slim.weight"] = torch.eye(neck, device=a.device)[a][..., None, None]
    s["slim.bias"] = torch.zeros(fine, device=a.device)
    for k in list(s):
        if k.startswith(("lateral.0.", "head.0.0.", "head.0.1.")):
            s[k] = s[k][a] if s[k].dim() else s[k]
        elif k.startswith(("head.0.3.", "head.0.4.", "head.1.0.", "head.1.1.")):
            s[k] = s[k][b] if s[k].dim() else s[k]
    s["head.0.3.weight"] = s["head.0.3.weight"][:, a]
    s["head.1.3.weight"] = s["head.1.3.weight"][:, b]
    return s


class Exported(nn.Module):
    """What a trained TextDetector computes, written to run faster. Same weights, same output (export.py checks it):

    - the channel flip and the division by the std are folded into the first convolution;
    - the FPN's upsampling has a constant factor (the input's sides are multiples of 32), which ONNX Runtime can run in
      its blocked layout, without reordering the maps around it;
    - at stride 2, the 2x2 transposed convolution and all after it work at stride 4, on the 4 output cells of each
      position side by side, and only the finished map is rearranged. At stride 2 they took a fifth of the time.
    """

    def __init__(self, model):
        super().__init__()
        assert not model.training
        self.stride = model.stride
        self.taps = model.backbone.taps
        self.features = nn.ModuleList(model.backbone.features[: self.taps[-1] + 1])
        self.lateral, self.slim, self.head = model.lateral, model.slim, model.head
        self.register_buffer("mean", model.mean)

        first = self.features[0][0]
        conv = nn.Conv2d(3, first.out_channels, first.kernel_size, first.stride, first.padding, bias=False)
        conv.weight.data = first.weight.data.flip(1) / model.std  # it reads BGR now
        self.features[0] = nn.Sequential(conv, *list(self.features[0].children())[1:])

        if self.stride == 2:
            up, bn = model.up[0], model.up[1]
            cin, c = up.in_channels, up.out_channels
            scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            # up.weight is [in, out, 2, 2]: output cell (i, j) of a position is a 1x1 convolution with weight[:, :, i, j]
            self.cells = nn.Conv2d(cin, 4 * c, 1)
            self.cells.weight.data = torch.cat([up.weight[:, :, i, j].t() * scale[:, None] for i in (0, 1) for j in (0, 1)])[
                ..., None, None].data.clone()
            self.cells.bias.data = (bn.bias - bn.running_mean * scale).repeat(4).data.clone()
            self.out = nn.Conv2d(4 * c, 4, 1, groups=4)
            self.out.weight.data = model.out.weight.data.repeat(4, 1, 1, 1)
            self.out.bias.data = model.out.bias.data.repeat(4)
        else:
            self.out = model.out

    def forward(self, x):
        x = x - self.mean
        feats = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self.taps:
                feats.append(x)
        p = self.lateral[-1](feats[-1])
        for i in range(len(feats) - 2, -1, -1):
            p = p if i else self.slim(p)
            p = self.lateral[i](feats[i]) + F.interpolate(p, scale_factor=2.0, mode="nearest")
        p = self.head(p)
        if self.stride == 2:
            return F.pixel_shuffle(torch.sigmoid(self.out(F.relu(self.cells(p)))), 2)
        return torch.sigmoid(self.out(p))
