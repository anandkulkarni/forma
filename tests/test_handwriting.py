"""Offline, synthetic examples for the tape, archive loader and line recognizer."""

import hashlib
import io
import tarfile
import unittest
import zipfile
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from forma import iam
from forma.runtime import Session
from forma.syntax import FormaError

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "handwriting"


class TapeTests(unittest.TestCase):
    def test_contributions_on_both_edges(self):
        s = Session()
        s.submit("x := tracked(3); z := x*x; total := z+z; y := tracked(3)")
        self.assertEqual(s.submit("primal(total)").term, 18.0)
        self.assertEqual(s.submit("backward(total, x)").term, 12.0)
        self.assertEqual(s.submit("backward(total, y)").term, 0.0)
        self.assertEqual(s.submit("backward(total, x)").term, 12.0)

    def test_chain_rule_and_zero_relu_derivative(self):
        s = Session()
        s.submit("x := tracked(2); y := tracked(0)")
        self.assertEqual(float(s.submit("backward((3*x-2)^2/x, x)").term), 8)
        self.assertEqual(float(s.submit("backward(relu(y), y)").term), 0)
        self.assertEqual(float(s.submit("backward(relu(-x), x)").term), 0)

    def test_examples_typecheck_without_training(self):
        for path in EXAMPLES.glob("*.forma"):
            with self.subTest(path=path):
                Session().submit(path.read_text(encoding="utf-8"), str(path), mode="check")

    def test_io_and_invalid_values(self):
        for src in (
            "f(x) := readImage(x)",
            "f(x) := prepareIAM(x)",
            "tracked(1)^tracked(2)",
            "symbol x: Real; tracked(x)",
            "primal(1/tracked(0))",
            "dropout(tracked(1),1)",
        ):
            with self.subTest(src=src), self.assertRaises(FormaError):
                Session().submit(src)


def member(archive, name, raw):
    info = tarfile.TarInfo(name)
    info.size = len(raw)
    archive.addfile(info, io.BytesIO(raw))


class ArchiveTests(unittest.TestCase):
    def test_cached_copy_requires_correct_digest(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {"test": (3, hashlib.sha256(b"abc").hexdigest())}
            with patch.dict(iam.FILES, files), patch.object(iam.urllib.request, "urlopen") as get:
                get.return_value = io.BytesIO(b"abc")
                path = iam.fetch(root, "test", lambda _: None)
                self.assertEqual(iam.fetch(root, "test", None), path)
                self.assertEqual(get.call_count, 1)
                path.write_bytes(b"def")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    iam.fetch(root, "test", None)

    def test_extract_only_the_split_ids(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            images, metadata, task = (root / s for s in ("images.tar", "ascii.tar", "task.zip"))
            rows = []
            with zipfile.ZipFile(task, "w") as z, tarfile.open(images, "w") as t:
                for i, part in enumerate(iam.SPLITS.values()):
                    key = f"a00-001-0{i}"
                    z.writestr(f"{iam.TASK}/{part}.txt", key + "\n")
                    rows.append(key + " err 1 2 3 4 5 6 two|words\n")
                    member(t, "../" + key + ".png", b"\x89PNG\r\n\x1a\nbytes")
                member(t, "../unwanted.png", b"ignored")
            with tarfile.open(metadata, "w") as t:
                member(t, "lines.txt", "".join(rows).encode())
            counts = iam.unpack(root, metadata, task, images)
            self.assertEqual(counts, dict.fromkeys(iam.SPLITS, 1))
            self.assertEqual((root / "train.tsv").read_text(), "a00-001-00\ttwo words\n")
            self.assertEqual(len(list((root / "lines").glob("*.png"))), 4)
            self.assertFalse((root / "unwanted.png").exists())


@unittest.skipUnless(all(find_spec(k) for k in ("torch", "numpy", "PIL")), "handwriting extra")
class TensorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def test_decoder_and_metrics(self):
        from forma.recognition import CODES, collapse, distance

        i = CODES["a"]
        text, confidence = collapse([i, i, 0, i], [0.6, 0.8, 1.0, 0.7])
        self.assertEqual(text, "aa")
        self.assertAlmostEqual(confidence, 0.75)
        self.assertEqual(collapse([0], [0.9]), ("", 0))
        self.assertEqual(distance("kitten", "sitting"), 3)
        self.assertEqual(distance(["a", "b"], ["b"]), 1)
        self.assertEqual(distance("", "abc"), 3)

    def test_shifted_views_use_empty_margins_and_preserve_character_scores(self):
        from types import SimpleNamespace

        import numpy as np
        import torch

        from forma.recognition import ALPHABET, CODES, predict, shifted

        edge = torch.zeros(1, 1, 5, 7)
        edge[0, 0, 1, 2] = 1
        moved = shifted(edge, 1)
        self.assertEqual(moved.shape, edge.shape)
        self.assertEqual(moved[0, 0, 0].tolist(), [0.5, 0.5, 0, 0, 0, 0, 0])
        self.assertEqual(float(moved.sum()), 1)
        # A narrow peak loses to the blank on one view. With three views the
        # blank correction should change the label, but leave its score at 0.4.
        probs = torch.zeros(1, 1, len(ALPHABET) + 1)
        probs[:, :, 0], probs[:, :, CODES["a"]] = 0.6, 0.4
        net = SimpleNamespace(factor=4, device="cpu", run=lambda _: probs.log())
        batch = [(np.zeros((48, 4), dtype=np.uint8), "a")]
        self.assertEqual(predict(net, batch), [("", 0.0)])
        [(text, score)] = predict(net, batch, 3)
        self.assertEqual(text, "a")
        self.assertAlmostEqual(score, 0.4)

    def test_tensor_backprop_matches_independent_autograd_reference(self):
        import torch
        from torch.nn import functional as F

        from forma.tape import Trace
        from forma.tensors import Adam, Network

        x, labels = Trace("input"), Trace("labels")
        w = Trace("weight", arg=("filter", (3, 1, 3, 3), "he"))
        b = Trace("weight", arg=("bias", (1, 3, 1, 1), "zeros"))
        layer = Trace("batchNorm", (Trace("conv2d", (x, w), 2),))
        pooled = Trace("maxPool", (Trace("relu", (layer,)),), (2, 2))
        seq = Trace("toSequence", (Trace("+", (pooled, b)),))
        net = Network(seq, "cpu", "ab", 2)
        net.set_loss(Trace("ctcLoss", (seq, labels)), labels)
        images = torch.randn(2, 1, 2, 12)
        targets = (torch.tensor([1, 1, 2]), [2, 1], [6, 4])
        loss, grads = net.run(images, targets)
        self.assertFalse(loss.requires_grad)
        filt, bias = [p.clone().requires_grad_() for p in net.params.values()]
        y = F.conv2d(images, filt, padding=(1, 2), dilation=(1, 2))
        y = F.batch_norm(y, None, None, training=True)
        logits = (F.max_pool2d(y.relu(), 2) + bias).squeeze(2).permute(2, 0, 1)
        ref = (
            F.ctc_loss(logits.log_softmax(2), targets[0], targets[2], targets[1], reduction="sum")
            / 2
        )
        ref.backward()
        torch.testing.assert_close(loss, ref)
        torch.testing.assert_close(grads[w], filt.grad)
        torch.testing.assert_close(grads[b], bias.grad)
        opt = Adam(net.params)
        initial = net.params[b].clone()
        opt.update(grads, 0.01)
        torch.testing.assert_close(
            net.params[b], initial - 0.01 * grads[b] / (grads[b].abs() + 1e-8)
        )

    def test_train_reload_evaluate_and_read_figure(self):
        from PIL import Image, ImageDraw

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "lines").mkdir()
            image = Image.new("L", (100, 48), 255)
            image.save(folder / "blank.png")
            ImageDraw.Draw(image).line((50, 3, 50, 45), fill=0, width=4)
            image.save(folder / "lines" / "a00-001-00.png")
            for split in ("train", "validation", "test"):
                (folder / (split + ".tsv")).write_text("a00-001-00\ti\n", encoding="utf-8")
            s = Session(output=lambda _: None)
            s.submit(f'dir := "{folder.as_posix()}"; file := "{folder.as_posix()}/model.npz"')
            s.submit(
                'net(x,n) := toSequence(maxPool(batchNorm(conv2d(x,weight("w",[n,1,3,3]))),[48,4]))'
            )
            s.submit("objective(x,y) := ctcLoss(x,y)")
            s.submit(
                'report := trainCTC(net, objective, dir, file, batch: 1, epochs: 2, device: "cpu")'
            )
            self.assertTrue((folder / "model.npz").is_file())
            s.submit('reader := loadCTC(net, file, device: "cpu")')
            s.submit("stats := evaluateCTC(reader, dir)")
            self.assertEqual(int(s.submit("stats.lines").term), 1)
            s.submit(f'pic := readImage("{folder.as_posix()}/blank.png")')
            self.assertEqual(s.submit("decodeCTC(reader, pic).text"), "")
            s.submit(f'lineFig := readImage("{folder.as_posix()}/lines/a00-001-00.png")')
            s.submit("answer := decodeCTC(reader, lineFig)")
            self.assertIsInstance(s.submit("answer.text"), str)
            self.assertTrue(0 <= float(s.submit("answer.confidence").term) <= 1)
            s.submit(
                'averaged := trainCTC(net, objective, dir, file, batch: 1, epochs: 2, device: "cpu", augment: "elastic", ema: 0.9)'
            )
            s.submit('v2 := loadCTC(net, file, device: "cpu")')
            self.assertEqual(s.submit("evaluateCTC(v2, dir, views: 3).lines").term, 1)
            self.assertIsInstance(s.submit("decodeCTC(v2, lineFig, views: 3).text"), str)
            for option in ("ema: 1", "ema: -1", 'augment: "unknown"'):
                with self.assertRaises(FormaError):
                    s.submit(f'trainCTC(net, objective, dir, file, device: "cpu", {option})')
            with self.assertRaisesRegex(FormaError, "views"):
                s.submit("decodeCTC(v2, lineFig, views: 2)")
            s.submit('other(x,n) := toSequence(maxPool(conv2d(x,weight("w",[n,1,1,1])),[48,4]))')
            with self.assertRaisesRegex(FormaError, "different network"):
                s.submit('loadCTC(other, file, device: "cpu")')
