# ./training/rec/model.py
"""Character recognizer student: a small CNN over the 32-px-thick line, a light transformer along it,
and per-slot heads (CenterNet-style, one slot per `stride` pixels of the line):
    heat  is a character centred in this slot?
    cls   which of the vocabulary's classes (the teacher's char_code_lut)
    reg   the character's box: distance from the slot centre to its start and end along the line,
          and its extent across the line, all / 32

Vertical inputs ([N, 3, 480, 32]) are transposed to [N, 3, 32, 480] and read by the same network.

`Exported` wraps it in the upstream recognizers' ONNX contract, so it drops into meikiocr and Hotaru
unchanged: inputs `images` [N, 3, H, W] (BGR in [0, 1]) and `orig_target_sizes` int64 [1, 2]
([W, H]; boxes are scaled to it), outputs `char_codes` int64 [N, K], `boxes` float32 [N, K, 4] (x1, y1,
x2, y2) and `scores` float32 [N, K], sorted by score (K = 48 horizontal, 24 vertical). Decoding is in
the graph: a slot is a character when its heat is a local maximum (MaxPool), and its score is
heat * class probability. Only the K hottest peaks are classified: the class head is the model's largest
layer, and most slots hold no character. The input may be any multiple of 32 long, up to 960 (vertical: 480).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

THICKNESS = 32


class InvertedResidual(nn.Module):
    def __init__(self, cin, cout, stride=(1, 1), expand=2):
        super().__init__()
        mid = cin * expand
        self.use_res = stride == (1, 1) and cin == cout
        self.block = nn.Sequential(
            nn.Conv2d(cin, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, 3, stride=stride, padding=1, groups=mid, bias=False), nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, cout, 1, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = self.block(x)
        return x + y if self.use_res else y


def encoder_layer(layer, x):
    """What `layer` (a pre-norm nn.TransformerEncoderLayer) computes in eval mode, on x [N, T, D]. Written out
    because nn.MultiheadAttention's reshapes fix T at the traced length when exported to ONNX."""
    attn = layer.self_attn
    n, t, d = x.shape
    qkv = F.linear(layer.norm1(x), attn.in_proj_weight, attn.in_proj_bias)
    q, k, v = qkv.reshape(n, t, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4).unbind(0)  # [N, heads, T, D/heads]
    weights = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(attn.head_dim), -1)
    x = x + attn.out_proj((weights @ v).transpose(1, 2).reshape(n, t, d))
    return x + layer.linear2(layer.activation(layer.linear1(layer.norm2(x))))


class Recognizer(nn.Module):
    def __init__(self, num_classes, vertical, width=1.0, dim=192, layers=2, heads=4, stride=4):
        super().__init__()
        assert stride == 4
        self.vertical, self.stride, self.num_classes = vertical, stride, num_classes
        c = [int(round(x * width)) for x in (32, 48, 64, 96, 128, 160)]
        self.backbone = nn.Sequential(
            nn.Conv2d(3, c[0], 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c[0]), nn.ReLU(inplace=True),  # 16 x L/2
            InvertedResidual(c[0], c[1], (2, 2)),          # 8 x L/4
            InvertedResidual(c[1], c[1]),
            InvertedResidual(c[1], c[2], (2, 1)),          # 4 x L/4
            InvertedResidual(c[2], c[2]),
            InvertedResidual(c[2], c[3]),
            InvertedResidual(c[3], c[4], (2, 1)),          # 2 x L/4
            InvertedResidual(c[4], c[4]),
            InvertedResidual(c[4], c[5], (2, 1)),          # 1 x L/4
            InvertedResidual(c[5], c[5]),
        )
        self.proj = nn.Sequential(nn.Conv1d(c[5], dim, 1), nn.GELU(),
                                  nn.Conv1d(dim, dim, 7, padding=3, groups=dim))  # local position cue
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 2, dropout=0.1, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.heat = nn.Linear(dim, 1)
        self.reg = nn.Linear(dim, 4)
        self.cls = nn.Linear(dim, num_classes)
        nn.init.constant_(self.heat.bias, -4.0)
        length = 480 if vertical else 960
        self.register_buffer("pos", self._sinusoid(length // stride, dim), persistent=False)

    @staticmethod
    def _sinusoid(n, d):
        pos = torch.arange(n).float()[:, None]
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe = torch.zeros(n, d)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        return pe[None]

    def encode(self, x):
        """x: [N, 3, H, W] BGR in [0, 1] -> slot features [N, T, D], which the heads read."""
        if self.vertical:
            x = x.transpose(2, 3)  # [N, 3, 32, 480]: the column read left to right
        x = (x - 0.5) / 0.25
        f = self.backbone(x)                       # [N, C, 1, T]
        f = self.proj(f.flatten(2))                # [N, D, T]
        f = f.transpose(1, 2) + self.pos[:, :f.shape[2]]
        if self.training:
            f = self.encoder(f)
        else:
            for layer in self.encoder.layers:
                f = encoder_layer(layer, f)
        return self.norm(f)

    def forward(self, x):
        """x: [N, 3, H, W] BGR in [0, 1] -> heat logits [N, T], class logits [N, T, C], reg [N, T, 4]."""
        f = self.encode(x)
        return self.heat(f).squeeze(-1), self.cls(f), self.reg(f)


class Exported(nn.Module):
    """The ONNX contract of the upstream recognizers (see the module docstring)."""

    def __init__(self, model, lut, top_k):
        super().__init__()
        self.model, self.top_k = model, top_k
        self.register_buffer("lut", torch.as_tensor(lut, dtype=torch.int64))

    def forward(self, images, orig_target_sizes):
        f = self.model.encode(images)                                               # [N, T, D]
        heat = torch.sigmoid(self.model.heat(f).squeeze(-1))                        # [N, T]
        reg = self.model.reg(f)
        peak = (heat == F.max_pool1d(heat[:, None], 3, 1, 1)[:, 0]).to(heat.dtype)
        # the K hottest peaks. Padding with K empty slots keeps K outputs for inputs shorter than K slots; an
        # empty slot reads the last real one, at score 0
        hot, slot = F.pad(heat * peak, (0, self.top_k)).topk(self.top_k, dim=1)     # [N, K]
        slot = torch.minimum(slot, torch.full_like(slot, 1) * (heat.shape[1] - 1))
        cls = self.model.cls(f.gather(1, slot[..., None].expand(-1, -1, f.shape[2])))
        prob, idx = torch.softmax(cls, -1).max(-1)                                  # [N, K]
        score = hot * prob
        s = self.model.stride
        centre = (torch.arange(heat.shape[1], device=heat.device, dtype=heat.dtype) + 0.5) * s
        r = reg * THICKNESS
        u1, u2 = centre - r[..., 0], centre + r[..., 1]
        v1, v2 = r[..., 2], r[..., 3]
        if self.model.vertical:
            boxes = torch.stack([v1, u1, v2, u2], -1)
            in_w, in_h = images.shape[3], images.shape[2]
        else:
            boxes = torch.stack([u1, v1, u2, v2], -1)
            in_w, in_h = images.shape[3], images.shape[2]
        size = orig_target_sizes.to(boxes.dtype)[0]                                # [W, H]
        scale = torch.stack([size[0] / in_w, size[1] / in_h, size[0] / in_w, size[1] / in_h])
        boxes = boxes * scale
        top, order = score.topk(self.top_k, dim=1)
        codes = self.lut[idx.gather(1, order)]
        boxes = boxes.gather(1, slot.gather(1, order)[..., None].expand(-1, -1, 4))
        return codes, boxes, top
