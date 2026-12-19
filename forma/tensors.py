"""Tensor kernels for a Forma trace. No autograd, modules or optimizer objects."""

import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .tape import forward, order, reverse

aten = torch.ops.aten


def kernel(node, parents, state, training):
    x = parents[0]
    if node.op == "conv2d":
        w = parents[1]
        if (
            x.ndim != 4
            or w.ndim != 4
            or any(k % 2 == 0 for k in w.shape[2:])
            or x.size(1) != w.size(1)
        ):
            raise ValueError("Convolution needs matching input channels and odd kernels")
        d = (1, node.arg)
        pad = (w.size(2) // 2, (w.size(3) // 2) * node.arg)
        y = F.conv2d(x, w, padding=pad, dilation=d)

        def conv_grad(g):
            return aten.convolution_backward(
                g, x, w, None, (1, 1), pad, d, False, (0, 0), 1, (True, True, False)
            )[:2]

        return y, conv_grad
    if node.op == "batchNorm":
        if not state:
            state.extend((x.new_zeros(x.size(1)), x.new_ones(x.size(1))))
        y, mu, inv = aten.native_batch_norm(x, None, None, *state, training, 0.1, 1e-5)
        return y, lambda g: aten.native_batch_norm_backward(
            g, x, None, *state, mu, inv, True, 1e-5, (True, False, False)
        )[:1]
    if node.op == "maxPool":
        k = node.arg
        y, indices = F.max_pool2d(x, k, return_indices=True)
        return y, lambda g: (
            aten.max_pool2d_with_indices_backward(g, x, k, k, (0, 0), (1, 1), False, indices),
        )
    if node.op == "dropout":
        if not training:
            return x, lambda g: (g,)
        y, mask = aten.native_dropout(x, node.arg, True)
        return y, lambda g: (g * mask / (1 - node.arg),)
    if node.op == "toSequence":
        if x.ndim != 4 or x.size(2) != 1:
            raise ValueError("Pool the image height to one before toSequence")
        return x.squeeze(2).permute(2, 0, 1), lambda g: (g.permute(1, 2, 0).unsqueeze(2),)
    if node.op == "ctcLoss":
        labels, lengths, frames = parents[1]
        logp = x.log_softmax(2).contiguous()
        nll, alpha = aten._ctc_loss(logp, labels, frames, lengths, 0, False)

        # The fused kernel differentiates through log-softmax as well as alignment.
        def ctc_grad(g):
            return aten._ctc_loss_backward(
                g.expand_as(nll).contiguous() / len(lengths),
                logp,
                labels,
                frames,
                lengths,
                nll,
                alpha,
                0,
                False,
            ), None

        return nll.mean(), ctc_grad
    return forward(node, *parents)


class Network:
    def __init__(self, logits, device, alphabet, height):
        self.device, self.alphabet, self.height = device, alphabet, height
        self.nodes = order(logits)
        self.params = {}
        self.buffers = {}
        self.stride = {}
        names = set()
        spec = []
        ids = {n: i for i, n in enumerate(self.nodes)}
        for n in self.nodes:
            spec.append((n.op, [ids[p] for p in n.parents], n.arg))
            if n.op == "weight":
                name, dims, init = n.arg
                if name in names:
                    raise ValueError(f"Duplicate weight {name}. Reuse its binding to share it.")
                names.add(name)
                w = torch.empty(dims, device=device, memory_format=torch.channels_last)
                if init in ("ones", "zeros"):
                    w.fill_(float(init == "ones"))
                else:
                    fan = (
                        math.prod(dims[1:]) if init == "he" else sum(dims[:2]) * math.prod(dims[2:])
                    )
                    w.normal_(0, math.sqrt(2 / fan))
                self.params[n] = w
            if n.op == "batchNorm":
                self.buffers[n] = []
            strides = {self.stride[p] for p in n.parents if self.stride[p]}
            if len(strides) > 1:
                raise ValueError("Branches have different horizontal strides")
            stride = 1 if n.op == "input" else next(iter(strides), 0)
            self.stride[n] = stride * (n.arg[1] if n.op == "maxPool" else 1)
        self.factor = self.stride[logits]
        if not self.params or not self.factor or self.factor > 64:
            raise ValueError("Connect the image and trainable weights to the output")
        self.spec = json.dumps([1, alphabet, height, spec])
        self.loss = []

    def set_loss(self, loss, labels):
        extra = [n for n in order(loss) if n not in self.stride]
        terms = [n for n in extra if n.op == "ctcLoss"]
        if (
            len(terms) != 1
            or terms[0].parents != (self.nodes[-1], labels)
            or any(
                n.op not in ("labels", "ctcLoss", "constant", "+", "-", "*", "/", "^")
                for n in extra
            )
        ):
            raise ValueError("Return a scalar loss built from ctcLoss(logits, targets)")
        self.loss = extra

    @torch.no_grad()
    def run(self, images, targets=None):
        training = targets is not None
        nodes = self.nodes + self.loss if training else self.nodes
        values = dict(self.params)
        rules = {}
        for n in nodes:
            if n.op == "input":
                values[n] = images
            elif n.op == "labels":
                values[n] = targets
            elif n.op == "constant":
                values[n] = n.arg
            elif n.op != "weight":
                value, rule = kernel(
                    n, [values[p] for p in n.parents], self.buffers.get(n), training
                )
                values[n] = value
                if training:
                    rules[n] = rule
            if n is self.nodes[-1]:
                expected = (images.size(3) // self.factor, images.size(0), len(self.alphabet) + 1)
                if tuple(values[n].shape) != expected:
                    raise ValueError(f"Expected sequence shape {expected}")
        result = values[nodes[-1]]
        if not training:
            return result
        if result.ndim:
            raise ValueError("The training objective must be scalar")
        return result, reverse(nodes, values, rules, torch.ones_like(result))

    def arrays(self):
        yield from self.params.values()
        for buffers in self.buffers.values():
            yield from buffers

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
            tmp = Path(out.name)
        try:
            with tmp.open("wb") as out:
                np.savez(out, *(a.cpu().numpy() for a in self.arrays()), spec=self.spec)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    def load(self, path):
        # Establish expected running-statistic shapes without touching the training set.
        self.run(torch.zeros(1, 1, self.height, 128, device=self.device))
        loaded = np.load(path, allow_pickle=False)
        if not isinstance(loaded, np.lib.npyio.NpzFile):
            raise TypeError("Expected a Forma NPZ checkpoint")
        with loaded as data:
            if "spec" not in data or data["spec"].item() != self.spec:
                raise ValueError("This checkpoint belongs to a different network")
            for i, dest in enumerate(self.arrays()):
                key = f"arr_{i}"
                if key not in data:
                    raise ValueError("Missing weight or running statistic")
                arr = data[key]
                if (
                    arr.shape != tuple(dest.shape)
                    or arr.dtype != np.float32
                    or not np.isfinite(arr).all()
                ):
                    raise ValueError(f"Invalid array {key} in checkpoint")
                dest.copy_(torch.from_numpy(arr))


class Adam:
    """Bias-corrected first and second moments for each named weight."""

    def __init__(self, params):
        self.params = params
        self.m = {n: torch.zeros_like(w) for n, w in params.items()}
        self.v = {n: torch.zeros_like(w) for n, w in params.items()}
        self.step = 0

    def update(self, grads, rate):
        self.step += 1
        b1, b2 = 0.9, 0.999
        scale = rate / (1 - b1**self.step)
        for n, w in self.params.items():
            g = grads[n]
            self.m[n].lerp_(g, 1 - b1)
            self.v[n].mul_(b2).addcmul_(g, g, value=1 - b2)
            denom = self.v[n].sqrt().div_(math.sqrt(1 - b2**self.step)).add_(1e-8)
            w.addcdiv_(self.m[n], denom, value=-scale)
