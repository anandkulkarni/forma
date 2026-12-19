"""Minibatches, training, and greedy CTC decoding for single-line figures."""

import copy
import io
import math
import random
import string
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F

from .graphics import Figure, render
from .iam import LINE_ID, SPLITS
from .syntax import FormaError
from .tape import Trace
from .tensors import Adam, Network
from .values import scalar

HEIGHT = 48
ALPHABET = " !\"#&'()*+,-./0123456789:;?" + string.ascii_uppercase + string.ascii_lowercase
CODES = {c: i + 1 for i, c in enumerate(ALPHABET)}


def read_image(path):
    with Image.open(path) as image:
        if image.width * image.height > 36_000_000:
            raise ValueError("Crop to a single line of text first")
        image = ImageOps.exif_transpose(image)
        if "A" in image.getbands() or "transparency" in image.info:
            bg = Image.new("RGBA", image.size, "white")
            image = Image.alpha_composite(bg, image.convert("RGBA"))
        return image.convert("L")


def pixels(image):
    """Scale a grayscale line consistently in training and inference."""
    width = max(16, min(1280, round(image.width * (HEIGHT - 4) / image.height)))
    a = np.asarray(image.resize((width, HEIGHT - 4), Image.Resampling.BILINEAR))
    if np.mean(a[[0, -1]]) < 128:
        a = 255 - a
    ink = np.clip((240.0 - a.astype(np.float32)) * (255 / 200), 0, 255).astype(np.uint8)
    return np.pad(ink, ((2, 2), (8, 8)))


def dataset(folder, split, limit):
    root = Path(folder)
    if split not in SPLITS:
        raise ValueError("Unknown dataset split")
    rows = (root / (split + ".tsv")).read_text(encoding="utf-8").splitlines()
    if not rows:
        raise ValueError("Empty dataset")

    def load(row):
        key, text = row.split("\t", 1)
        if not LINE_ID.fullmatch(key) or not text.strip() or any(c not in CODES for c in text):
            raise ValueError("Invalid line ID or transcription")
        return pixels(read_image(root / "lines" / (key + ".png"))), text

    with ThreadPoolExecutor(max_workers=6) as pool:
        return sorted(pool.map(load, rows[:limit]), key=lambda pair: pair[0].shape[1])


def batches(data, size, rng=None):
    # Shuffle in nearby width buckets, then shuffle the batches. Every line occurs once.
    groups = []
    for i in range(0, len(data), 6 * size):
        group = data[i : i + 6 * size]
        if rng:
            rng.shuffle(group)
        groups.extend(group[j : j + size] for j in range(0, len(group), size))
    if rng:
        rng.shuffle(groups)
    return groups


def elastic(x, widths, scaled):
    """Jitter writing width, baseline, local spacing and ink thickness."""
    count, _, height, width = x.shape
    r = torch.rand(count, 5, device=x.device) * 2 - 1
    transform = x.new_zeros(count, 2, 3)
    # Align the rescaled line with the left margin of its batch slot.
    transform[:, 0, 0] = x.new_tensor([a / b for a, b in zip(widths, scaled)])
    transform[:, 0, 2] = transform[:, 0, 0] - 1
    transform[:, 0, 1] = 0.38 * height / width * r[:, 0]
    transform[:, 1, 1] = 1 + 0.10 * r[:, 1]
    transform[:, 1, 2] = 0.06 * r[:, 2]
    grid = F.affine_grid(transform, x.shape, align_corners=False)
    # Interpolate sparse displacements so neighboring strokes move together.
    offsets = x.new_empty(count, 2, 3, max(2, width // 48)).uniform_(-1, 1)
    offsets[:, 0] *= 5 / width
    offsets[:, 1] *= 3 / height
    grid += F.interpolate(offsets, (height, width), mode="bilinear", align_corners=False).permute(
        0, 2, 3, 1
    )
    ink = F.grid_sample(x, grid, align_corners=False)
    stroke = r[:, 3, None, None, None]
    thick = F.max_pool2d(ink, 3, 1, 1)
    thin = -F.max_pool2d(-ink, 3, 1, 1)
    ink = ink.lerp(torch.where(stroke > 0, thick, thin), 0.42 * stroke.abs())
    return (ink * (1 + 0.20 * r[:, 4, None, None, None])).clamp_(0, 1)


def inputs(net, batch, training=False, *, stretch=None):
    widths = [a.shape[1] for a, _ in batch]
    scaled = widths
    if training and stretch is not None:
        scaled = [round(w * stretch.uniform(0.82, 1.18)) for w in widths]
    frames = [w // net.factor for w in scaled]
    width = math.ceil(max(max(widths), max(scaled)) / 64) * 64
    padded = np.zeros((len(batch), 1, HEIGHT, width), np.uint8)
    for i, (a, _) in enumerate(batch):
        padded[i, 0, :, : widths[i]] = a
    x = torch.from_numpy(padded).to(device=net.device, dtype=torch.float32).div_(255)
    if training and stretch is not None:
        x = elastic(x, widths, scaled)
    elif training:
        # Vertical shift, stroke slant and small scale changes with a fixed left margin.
        r = torch.rand(len(batch), 4, device=net.device) * 2 - 1
        transform = x.new_zeros(len(batch), 2, 3)
        transform[:, 0, 0] = 1 + 0.06 * r[:, 0].abs()
        transform[:, 0, 2] = transform[:, 0, 0] - 1
        transform[:, 0, 1] = 0.30 * HEIGHT / width * r[:, 1]
        transform[:, 1, 1] = 1 + 0.08 * r[:, 2]
        transform[:, 1, 2] = 0.065 * r[:, 3]
        grid = F.affine_grid(transform, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, align_corners=False)
    return x.contiguous(memory_format=torch.channels_last), frames


def targets(net, batch, frames):
    ids, lengths = [], []
    for (_, text), length in zip(batch, frames):
        needed = len(text) + sum(a == b for a, b in pairwise(text))
        if length < needed:
            raise ValueError("Too few CTC frames. Reduce horizontal pooling.")
        ids.extend(CODES[c] for c in text)
        lengths.append(len(text))
    return torch.tensor(ids, device=net.device, dtype=torch.long), lengths, frames


def collapse(ids, scores):
    """Merge equal adjacent labels before dropping blanks. Keep each run's peak."""
    previous, result, peaks = 0, [], []
    for label, score in zip(ids, scores, strict=True):
        if label:
            if label != previous:
                result.append(ALPHABET[label - 1])
                peaks.append(score)
            else:
                peaks[-1] = max(peaks[-1], score)
        previous = label
    return "".join(result), sum(peaks) / len(peaks) if peaks else 0.0


def shifted(x, direction):
    """Translate the sampling grid by ±1 row and ±1.5 columns without wraparound."""
    h, w = x.shape[-2:]
    padded = F.pad(x, (2, 2, 1, 1))
    y = 1 + direction
    u = 0 if direction < 0 else 3
    rows = padded[:, :, y : y + h]
    return 0.5 * (rows[:, :, :, u : u + w] + rows[:, :, :, u + 1 : u + 1 + w])


def predict(net, batch, views=1):
    x, frames = inputs(net, batch)
    probs = net.run(x).softmax(2)
    if views == 3:
        # Run sequentially to bound peak device memory. Averaging broadens narrow
        # character peaks. Compensate the CTC blank for decoding only.
        for direction in (-1, 1):
            probs.add_(net.run(shifted(x, direction)).softmax(2))
        probs.div_(3)
        probs[:, :, 0].mul_(math.exp(-0.6))
    scores, ids = probs.max(2)
    labels, values = ids.T.tolist(), scores.T.tolist()
    return [collapse(row[:n], conf[:n]) for row, conf, n in zip(labels, values, frames)]


def distance(ref, hyp):
    """Levenshtein distance with one bit per reference position (Myers)."""
    if not ref:
        return len(hyp)
    masks = {}
    for j, c in enumerate(ref):
        masks[c] = masks.get(c, 0) | (1 << j)
    top = 1 << (len(ref) - 1)
    good, bad, edits = -1, 0, len(ref)
    for c in hyp:
        equal = masks.get(c, 0)
        v = equal | bad
        h = (((equal & good) + good) ^ good) | equal
        expand, shrink = bad | ~(h | good), good & h
        edits += bool(expand & top) - bool(shrink & top)
        expand = (expand << 1) | 1
        good, bad = (shrink << 1) | ~(v | expand), expand & v
    return edits


def measure(net, data, batch, tick, views=1):
    ce = we = chars = words = 0
    for group in batches(data, batch):
        tick()
        for (_, ref), (text, _) in zip(group, predict(net, group, views)):
            ce += distance(ref, text)
            we += distance(ref.split(), text.split())
            chars += len(ref)
            words += len(ref.split())
    return ce / chars, we / max(1, words)


def train(net, folder, path, opts, output, tick):
    epochs, size, rate = opts.get("epochs", 30), opts.get("batch", 16), opts.get("rate", 0.001)
    if epochs < 1 or not 0 < rate <= 1:
        raise ValueError("Use positive epochs and a learning rate in (0,1]")
    augment, ema = opts.get("augment", "affine"), opts.get("ema", 0)
    if augment not in ("affine", "elastic") or not 0 <= ema < 1:
        raise ValueError("Use affine or elastic augmentation and 0 <= ema < 1")
    rng = random.Random(opts.get("seed", 42))
    stretch = rng if augment == "elastic" else None
    averaged = None
    optim = Adam(net.params)
    output(f"Loading training and validation lines on {net.device}")
    data = dataset(folder, "train", opts.get("limit"))
    valid = dataset(folder, "validation", opts.get("limit"))
    count = sum(p.numel() for p in net.params.values())
    output(f"{count:,} parameters, {len(data)} training lines, {len(valid)} validation lines")
    best = math.inf
    steps = epochs * math.ceil(len(data) / size)
    for epoch in range(1, epochs + 1):
        start = time.monotonic()
        total = 0
        for group in batches(data, size, rng):
            tick()
            x, frames = inputs(net, group, training=True, stretch=stretch)
            loss, grads = net.run(x, targets(net, group, frames))
            progress = optim.step / steps
            warmup = min(1.0, (optim.step + 1) / min(100, steps))
            lr = rate * warmup * (0.55 + 0.45 * math.cos(math.pi * progress))
            optim.update(grads, lr)
            if ema:
                if averaged is None:
                    # Include the running normalization statistics created on the first pass.
                    averaged = copy.deepcopy(net)
                else:
                    for dest, src in zip(averaged.arrays(), net.arrays(), strict=True):
                        dest.lerp_(src, 1 - ema)
            total += loss * len(group)
        avg = float(total) / len(data)
        if not math.isfinite(avg):
            raise ValueError("Non-finite loss. Check the network and learning rate.")
        candidate = averaged or net
        cer, wer = measure(candidate, valid, size, tick)
        improved = cer < best
        if improved:
            best, selected = cer, epoch
            candidate.save(path)
        output(
            f"Epoch {epoch}/{epochs}  loss {avg:.3f}  validation CER {cer:.2%}  WER {wer:.2%}"
            f"  {time.monotonic() - start:.1f}s" + ("  saved" if improved else "")
        )
    return {"epoch": scalar(selected), "cer": scalar(best), "path": path}


def make_network(engine, fn, device, at):
    if getattr(getattr(fn, "node", None), "tag", None) not in ("def", "fn"):
        raise FormaError(at, "E_TYPE", "Pass a pure network function.")
    logits = engine.apply(fn, [Trace("input"), scalar(len(ALPHABET) + 1)], {}, at)
    if not isinstance(logits, Trace):
        raise TypeError("The network must return a sequence trace")
    return Network(logits, device, ALPHABET, HEIGHT)


def run(engine, name, args, opts, at):
    def tick():
        engine.tick(at)

    if name == "readImage":
        return Figure("image", read_image(args[0]), (), {})
    if not 1 <= opts.get("batch", 16) <= 256 or opts.get("limit", 1) < 1:
        raise ValueError("Use a batch size of 1 to 256 and a positive line limit")
    if name in ("decodeCTC", "evaluateCTC"):
        net, source = args
        views = opts.get("views", 1)
        if views not in (1, 3):
            raise ValueError("Choose 1 or 3 views")
        if not isinstance(net, Network):
            raise ValueError("Expected a loaded recognizer")
        if name == "evaluateCTC":
            data = dataset(source, opts.get("split", "test"), opts.get("limit"))
            cer, wer = measure(net, data, opts.get("batch", 16), tick, views)
            return {"lines": scalar(len(data)), "cer": scalar(cer), "wer": scalar(wer)}
        if not isinstance(source, Figure):
            raise ValueError("Expected a figure")
        if source.kind == "image":
            image = source.data
        else:
            stream = io.BytesIO()
            render(source, stream, (1280, 160), at)
            image = read_image(stream)
        a = pixels(image)
        text, confidence = predict(net, [(a, "")], views)[0] if a.any() else ("", 0.0)
        return {"text": text, "confidence": scalar(confidence)}

    device = opts.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in ("cpu", "cuda") or device == "cuda" and not torch.cuda.is_available():
        raise ValueError("Choose auto, cpu or an available cuda device")
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device == "cuda" else []):
        seed = opts.get("seed", 42)
        torch.random.default_generator.manual_seed(seed)
        if device == "cuda":
            torch.cuda.manual_seed(seed)
        net = make_network(engine, args[0], device, at)
        if name == "loadCTC":
            net.load(args[1])
            return net
        _, objective, folder, path = args
        if getattr(getattr(objective, "node", None), "tag", None) not in ("def", "fn"):
            raise ValueError("Pass a pure loss function")
        labels = Trace("labels")
        loss = engine.apply(objective, [net.nodes[-1], labels], {}, at)
        if not isinstance(loss, Trace):
            raise TypeError("The loss must return a trace")
        net.set_loss(loss, labels)
        return train(net, folder, path, opts, engine.session.output, tick)
