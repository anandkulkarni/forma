"""Architecture figures are pure descriptions until explicitly rendered."""

import io
import unittest
import xml.etree.ElementTree as ET
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from forma.runtime import Session
from forma.syntax import FormaError

INK = Path(__file__).resolve().parents[1] / "examples" / "handwriting"


class DiagramTests(unittest.TestCase):
    def test_reader_shape_and_parameters_without_weights_or_torch(self):
        s = Session(roots=[str(INK)], output=self.fail)
        s.submit("import Ink as ink")
        for name, expected in (("network", 1_720_688), ("deep", 2_310_512)):
            with self.subTest(name=name):
                g = s.submit(f"networkDiagram(ink.{name}, input: [1,48,768], classes: 80)").data
                self.assertEqual(g.mode, "blocks")
                self.assertEqual(g.parameters, expected)
                self.assertEqual(g.layers[-1].shape, (192, 80))
                self.assertEqual(g.layers[1].shape, (32, 24, 384))
                self.assertEqual(
                    sum(l.kind == "residual" for l in g.layers), 4 if name == "network" else 9
                )
        graph = s.submit('networkDiagram(ink.deep, classes: 80, detail: "ops")').data
        self.assertEqual(graph.mode, "graph")
        self.assertEqual(graph.parameters, 2_310_512)
        self.assertEqual(sum(layer.name == "Add" for layer in graph.layers), 10)
        with self.assertRaisesRegex(FormaError, "E_SHAPE"):
            s.submit("networkDiagram(ink.deep, input: [3,48,768], classes: 80)")

    def test_shared_scalars_and_residual_edges(self):
        s = Session(output=self.fail)
        s.submit("x := tracked(3); y := x*x; z := relu(y) + y")
        g = s.submit("networkDiagram(z)").data
        self.assertEqual(g.parameters, 1)
        self.assertEqual(g.layers[1].parents, (0, 0))
        self.assertEqual(g.layers[-1].parents, (2, 1))
        s.submit("branch(a,b) := relu(a) + relu(b)")
        self.assertEqual(s.submit("networkDiagram(branch)").data.layers[-1].name, "Add")

    def test_widths_named_layers_and_bad_inputs(self):
        s = Session()
        g = s.submit('networkDiagram([4,5,2], labels: ["Pixels","Features","Score"])').data
        self.assertEqual(g.parameters, 37)
        self.assertEqual(g.layers[1].name, "Features")
        graph = s.submit(
            'networkDiagram(["in","a","b","sum"], edges:[[1,2],[1,3],[2,4],[3,4]])'
        ).data
        self.assertEqual(graph.rows, ((0,), (1, 2), (3,)))
        for source in (
            "networkDiagram(2)",
            "networkDiagram([1,-2])",
            'networkDiagram([2,3], labels:["x"])',
            'networkDiagram([1,2], palette:"invalid")',
            'networkDiagram(["a","b"], edges:[[1,2],[2,1]])',
            'networkDiagram(["a","b"], edges:[[1,3]])',
            'networkDiagram(["a","b"], edges:[[1,2],[1,2]])',
            'networkDiagram([2,3]) + theme("paper")',
        ):
            with self.subTest(source=source), self.assertRaises(FormaError):
                s.submit(source)

    @unittest.skipUnless(find_spec("matplotlib"), "requires plots")
    def test_editable_vector_output_and_scaled_png(self):
        from PIL import Image

        from forma.graphics import render

        s = Session(roots=[str(INK)])
        s.submit("import Ink as ink")
        with TemporaryDirectory() as folder:
            for i, source in enumerate(
                (
                    'networkDiagram([12,16,3],palette:"mono",title:"A & B")',
                    'networkDiagram(["Input","Left","Right","Sum"], edges:[[1,2],[1,3],[2,4],[3,4],[1,4]])',
                    "networkDiagram(ink.deep, input:[1,48,768],classes:80)",
                    "networkDiagram((tracked(1)+tracked(2))^2)",
                )
            ):
                with self.subTest(case=i):
                    s.submit(f"fig{i} := {source}")
                    path = Path(folder) / f"chart{i}"
                    for suffix in (".pdf", ".svg"):
                        s.submit(f'save(fig{i}, "{path.as_posix()}{suffix}")')
                    svg = ET.parse(path.with_suffix(".svg"))
                    self.assertTrue(svg.findall(".//{*}text"))
                    self.assertFalse(svg.findall(".//{*}image"))
                    if i == 0:
                        self.assertIn("A & B", list(svg.getroot().itertext()))
                    if i == 2:
                        self.assertIn("2,310,512 parameters", list(svg.getroot().itertext()))
                    pdf = path.with_suffix(".pdf").read_bytes()
                    self.assertIn(b"/FontFile2", pdf)
                    self.assertNotIn(b"/Subtype /Image", pdf)
                    buf = io.BytesIO()
                    render(s.env[f"fig{i}"], buf, (640, 480), None)
                    with Image.open(buf) as image:
                        self.assertEqual(image.size, (640, 480))
