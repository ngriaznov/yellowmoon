"""Big-LaMa with every BatchNorm folded into its convolution: the fold, the architecture description and a reference graph.

Python is for converting weights and writing test fixtures only (`AGENTS.md` rule 6). The Rust runtime (`ym_ml::inpaint`, OR-11)
rebuilds the network from the safetensors header written by `export.py`; `forward()` below is the same graph in PyTorch, written
from that description and nothing else, so that a mistake in the description shows up as a difference from the authors' model
(`export.py` checks that difference on every run).

The graph (inference; `N` x 4 x 512 x 512 in, `N` x 3 x 512 x 512 out):

    x      = concat(rgb * (1 - mask), mask)                         rgb in [0, 1], mask 1 = hole, 4 channels
    x      = reflect-pad 3, conv 7x7 4 -> 64, ReLU                  `init`
    x      = reflect-pad 1, conv 3x3 stride 2, ReLU                 `down.0` 64 -> 128, `down.1` 128 -> 256
    (l, g) = reflect-pad 1, conv 3x3 stride 2 (two convolutions of the same input)   `down.2`: 256 -> 128 local and 384 global, ReLU
    18 times (`block.i`), each two FFC units c1 then c2, a residual add at the end:
        unit(l, g):  l' = ReLU(l2l(l) + g2l(g))           3 x 3 convolutions, reflect-pad 1 (the bias of the BatchNorm is on l2l)
                     g' = ReLU(l2g(l) + spectral(g))      l2g: 3 x 3 convolution, reflect-pad 1 (the bias is on l2g)
        spectral(g): y = ReLU(spec.in(g))                 1 x 1 convolution 384 -> 192
                     F = rfft2(y, norm = "ortho")          over the two spatial axes: 192 x H x (W/2 + 1) complex
                     F = interleave(real, imag)            channel 2c is the real part of channel c, channel 2c + 1 the imaginary part: 384
                     F = ReLU(spec.fu(F))                  1 x 1 convolution 384 -> 384
                     F = complex(F[0::2], F[1::2])         back to 192 complex channels
                     z = irfft2(F, s = (H, W), norm = "ortho")
                     return spec.out(y + z)                1 x 1 convolution 192 -> 384, no bias
        (l, g) = (l + c2(c1(l, g)).l, g + c2(c1(l, g)).g)
    x      = concat(l, g)                                    512 channels
    3 times: transposed convolution 3x3 stride 2, padding 1, output padding 1, ReLU      `up.0` 512 -> 256, `up.1` -> 128, `up.2` -> 64
    x      = reflect-pad 3, conv 7x7 64 -> 3, sigmoid         `head`

Folding (inference-mode BatchNorm: `y = (x - mean) / sqrt(var + eps) * gamma + beta`, eps 1e-5): the scale `s = gamma /
sqrt(var + eps)` multiplies the output channel of the weights, the shift `t = beta - mean * s` is the bias. Where a BatchNorm
follows the SUM of two convolutions (an FFC unit's `l2l + g2l`, or `l2g + spectral`), the scale is applied to each addend's
last linear map and the shift is kept once, as the bias of `l2l` or of `l2g`; the last linear map of `spectral` is `spec.out`
(a 1 x 1 convolution without bias, so the scale folds into it exactly). The two BatchNorms inside `spectral` (after `spec.in`
and after `spec.fu`) follow a single convolution each and fold into it. Everything is computed in f64 and then rounded to f32;
the shipped file rounds again to f16.
"""

from __future__ import annotations

import json

BN_EPS = 1e-5
FORMAT = "yellowmoon-inpaint"
VERSION = 1
SIZE = 512
BLOCKS = 18
LOCAL = 128
GLOBAL = 384


def _fold(conv_w, bn, torch, *, transposed: bool = False, conv_b=None):
    """`(weight, bias)` in f64 of a convolution followed by the BatchNorm `bn` (a dict of its four tensors)."""
    scale = bn["weight"].double() / torch.sqrt(bn["running_var"].double() + BN_EPS)
    shift = bn["bias"].double() - bn["running_mean"].double() * scale
    weight = conv_w.double()
    weight = weight * (scale[None, :, None, None] if transposed else scale[:, None, None, None])
    bias = shift if conv_b is None else conv_b.double() * scale + shift
    return weight, bias


def fold_state(state: dict) -> dict:
    """The folded tensors (f32, by the names of this file's docstring) of the authors' generator state dict."""
    import torch

    def bn(prefix):
        return {k: state[f"{prefix}.{k}"] for k in ("weight", "bias", "running_mean", "running_var")}

    out: dict = {}

    def put(name, tensor):
        out[name] = tensor.float().contiguous()

    w, b = _fold(state["model.1.ffc.convl2l.weight"], bn("model.1.bn_l"), torch)
    put("init.weight", w), put("init.bias", b)
    for i in (0, 1):
        w, b = _fold(state[f"model.{i + 2}.ffc.convl2l.weight"], bn(f"model.{i + 2}.bn_l"), torch)
        put(f"down.{i}.weight", w), put(f"down.{i}.bias", b)
    w, b = _fold(state["model.4.ffc.convl2l.weight"], bn("model.4.bn_l"), torch)
    put("down.2.l2l.weight", w), put("down.2.l2l.bias", b)
    w, b = _fold(state["model.4.ffc.convl2g.weight"], bn("model.4.bn_g"), torch)
    put("down.2.l2g.weight", w), put("down.2.l2g.bias", b)

    for i in range(BLOCKS):
        for c in (1, 2):
            p = f"model.{5 + i}.conv{c}"
            q = f"block.{i}.c{c}"
            ffc = f"{p}.ffc"
            bl, bg = bn(f"{p}.bn_l"), bn(f"{p}.bn_g")
            # local output: BatchNorm over l2l + g2l
            w, b = _fold(state[f"{ffc}.convl2l.weight"], bl, torch)
            put(f"{q}.l2l.weight", w), put(f"{q}.l2l.bias", b)
            w, _ = _fold(state[f"{ffc}.convg2l.weight"], bl, torch)
            put(f"{q}.g2l.weight", w)
            # global output: BatchNorm over l2g + spectral
            w, b = _fold(state[f"{ffc}.convl2g.weight"], bg, torch)
            put(f"{q}.l2g.weight", w), put(f"{q}.l2g.bias", b)
            scale = bg["weight"].double() / torch.sqrt(bg["running_var"].double() + BN_EPS)
            put(f"{q}.spec.out.weight", state[f"{ffc}.convg2g.conv2.weight"].double() * scale[:, None, None, None])
            w, b = _fold(state[f"{ffc}.convg2g.conv1.0.weight"], bn(f"{ffc}.convg2g.conv1.1"), torch)
            put(f"{q}.spec.in.weight", w), put(f"{q}.spec.in.bias", b)
            w, b = _fold(state[f"{ffc}.convg2g.fu.conv_layer.weight"], bn(f"{ffc}.convg2g.fu.bn"), torch)
            put(f"{q}.spec.fu.weight", w), put(f"{q}.spec.fu.bias", b)

    for i, index in enumerate((24, 27, 30)):
        w, b = _fold(state[f"model.{index}.weight"], bn(f"model.{index + 1}"), torch, transposed=True, conv_b=state[f"model.{index}.bias"])
        put(f"up.{i}.weight", w), put(f"up.{i}.bias", b)
    put("head.weight", state["model.34.weight"]), put("head.bias", state["model.34.bias"])
    return out


def architecture() -> dict:
    """The description a loader needs to rebuild the graph (stored as JSON in the safetensors header, key `architecture`)."""
    unit = {
        "kernel": 3, "dilation": 1, "stride": 1, "padding": 1, "padding_mode": "reflect", "activation": "relu",
        "tensors": {
            "l2l": "block.{i}.c{c}.l2l.weight [128,128,3,3] and .bias [128] (the folded BatchNorm shift of the local output)",
            "g2l": "block.{i}.c{c}.g2l.weight [128,384,3,3], no bias",
            "l2g": "block.{i}.c{c}.l2g.weight [384,128,3,3] and .bias [384] (the folded BatchNorm shift of the global output)",
            "spec.in": "block.{i}.c{c}.spec.in.weight [192,384,1,1] and .bias [192], then ReLU",
            "spec.fu": "block.{i}.c{c}.spec.fu.weight [384,384,1,1] and .bias [384], then ReLU",
            "spec.out": "block.{i}.c{c}.spec.out.weight [384,192,1,1], no bias",
        },
        "local_out": "ReLU(l2l(l) + g2l(g))",
        "global_out": "ReLU(l2g(l) + spec.out(y + irfft2(deinterleave(ReLU(spec.fu(interleave(rfft2(y))))))))  with y = ReLU(spec.in(g))",
    }
    return {
        "format": FORMAT,
        "version": VERSION,
        "model": "big-lama",
        "storage": "F16, except init.*, down.0.*, down.1.* and every *.bias, which are F32 (f16 rounding of the first layers is amplified by the 18 blocks, see export.py); a loader reads each tensor's own dtype and computes in f32",
        "batchnorm": "folded into the convolutions; inference only; nothing is left to normalise",
        "input": {
            "size_px": SIZE, "channels": 4,
            "layout": "NCHW; channels 0..2 = RGB in [0, 1] with the hole's pixels set to 0 (rgb * (1 - mask)); channel 3 = the mask, 1 = hole, 0 = known",
        },
        "output": {"channels": 3, "activation": "sigmoid", "range": [0.0, 1.0], "layout": "NCHW RGB in [0, 1]; the caller keeps the known pixels"},
        "padding": "every padded convolution pads by reflection (the border pixel is not repeated) and then runs with no padding",
        "init": {"tensors": "init.weight [64,4,7,7], init.bias [64]", "pad": 3, "kernel": 7, "stride": 1, "in": 4, "out": 64, "activation": "relu"},
        "down": [
            {"tensors": "down.0.weight [128,64,3,3], down.0.bias [128]", "in": 64, "out": 128, "kernel": 3, "stride": 2, "pad": 1, "activation": "relu"},
            {"tensors": "down.1.weight [256,128,3,3], down.1.bias [256]", "in": 128, "out": 256, "kernel": 3, "stride": 2, "pad": 1, "activation": "relu"},
            {
                "tensors": "down.2.l2l.weight [128,256,3,3], down.2.l2l.bias [128], down.2.l2g.weight [384,256,3,3], down.2.l2g.bias [384]",
                "in": 256, "out_local": LOCAL, "out_global": GLOBAL, "kernel": 3, "stride": 2, "pad": 1, "activation": "relu",
                "note": "the output is the pair (local, global); both are computed from the same 256-channel input",
            },
        ],
        "blocks": {
            "count": BLOCKS, "channels": LOCAL + GLOBAL, "local_channels": LOCAL, "global_channels": GLOBAL, "ratio_global": 0.75,
            "units_per_block": 2, "unit": unit,
            "residual": "(l, g) = (l + local_out of c2, g + global_out of c2), c2 applied to the output of c1; the input of c1 is the block's input",
            "spectral": {
                "fft": "rfft2 over the last two axes (height, width) of the 192 x H x W map, normalisation ortho (1/sqrt(H*W) both ways); H = W = 64 for a 512 px input",
                "complex_width": "W / 2 + 1",
                "layout": "interleaved: channel 2c of the 384-channel map is the real part of channel c, channel 2c + 1 its imaginary part (after the transform and before the inverse)",
                "inverse": "irfft2 with the output size (H, W), ortho",
                "power_of_two": "H and W are powers of two for a 512 px input, so a radix-2 FFT covers them",
            },
        },
        "up": [
            {"tensors": f"up.{i}.weight [{a},{b},3,3], up.{i}.bias [{b}]", "in": a, "out": b, "kernel": 3, "stride": 2, "padding": 1, "output_padding": 1, "activation": "relu"}
            for i, (a, b) in enumerate(((512, 256), (256, 128), (128, 64)))
        ],
        "up_note": "weight layout of a transposed convolution is [in, out, k, k] (PyTorch's ConvTranspose2d)",
        "head": {"tensors": "head.weight [3,64,7,7], head.bias [3]", "pad": 3, "kernel": 7, "in": 64, "out": 3, "activation": "sigmoid"},
    }


def forward(tensors: dict, image, mask):
    """The folded network in PyTorch, written from `architecture()`: `image` [N,3,512,512] in [0,1], `mask` [N,1,512,512] (1 = hole)."""
    import torch
    import torch.nn.functional as F

    def conv(x, name, stride=1, pad=0):
        if pad:
            x = F.pad(x, (pad,) * 4, mode="reflect")
        return F.conv2d(x, tensors[f"{name}.weight"], tensors.get(f"{name}.bias"), stride=stride)

    def conv_nb(x, name, pad=0):
        if pad:
            x = F.pad(x, (pad,) * 4, mode="reflect")
        return F.conv2d(x, tensors[f"{name}.weight"])

    def spectral(g, q):
        y = F.relu(F.conv2d(g, tensors[f"{q}.spec.in.weight"], tensors[f"{q}.spec.in.bias"]))
        spectrum = torch.fft.rfftn(y, dim=(-2, -1), norm="ortho")
        n, c, h, w = spectrum.shape
        flat = torch.stack((spectrum.real, spectrum.imag), dim=2).reshape(n, 2 * c, h, w)
        flat = F.relu(F.conv2d(flat, tensors[f"{q}.spec.fu.weight"], tensors[f"{q}.spec.fu.bias"]))
        pair = flat.reshape(n, c, 2, h, w)
        z = torch.fft.irfftn(torch.complex(pair[:, :, 0], pair[:, :, 1]), s=y.shape[-2:], dim=(-2, -1), norm="ortho")
        return F.conv2d(y + z, tensors[f"{q}.spec.out.weight"])

    def unit(l, g, q):
        new_l = F.relu(conv(l, f"{q}.l2l", pad=1) + conv_nb(g, f"{q}.g2l", pad=1))
        new_g = F.relu(conv(l, f"{q}.l2g", pad=1) + spectral(g, q))
        return new_l, new_g

    x = torch.cat([image * (1.0 - mask), mask], dim=1)
    x = F.relu(conv(x, "init", pad=3))
    x = F.relu(conv(x, "down.0", stride=2, pad=1))
    x = F.relu(conv(x, "down.1", stride=2, pad=1))
    l = F.relu(conv(x, "down.2.l2l", stride=2, pad=1))
    g = F.relu(conv(x, "down.2.l2g", stride=2, pad=1))
    for i in range(BLOCKS):
        a, b = unit(l, g, f"block.{i}.c1")
        a, b = unit(a, b, f"block.{i}.c2")
        l, g = l + a, g + b
    x = torch.cat([l, g], dim=1)
    for i in range(3):
        x = F.relu(F.conv_transpose2d(x, tensors[f"up.{i}.weight"], tensors[f"up.{i}.bias"], stride=2, padding=1, output_padding=1))
    return torch.sigmoid(conv(x, "head", pad=3))


def header_json() -> str:
    """`architecture()` as the one-line JSON stored in the header."""
    return json.dumps(architecture(), sort_keys=True, separators=(",", ":"))
