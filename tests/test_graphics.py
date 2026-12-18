import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from forma.graphics import segments
from forma.runtime import Session
from forma.syntax import FormaError


class GraphicsTests(unittest.TestCase):
    def test_exclusions(self):
        for expr in ("1/x", "x/x", "1/(x-1/3)"):
            with self.subTest(expr=expr):
                s = Session()
                fig = s.submit(f"symbol x: Real; plot({expr}, x in interval(-1,1))")
                x, domain = fig.domains[0]
                paths, gaps = segments(fig.data, x.term, domain, None)
                self.assertEqual(len(paths), 2)
                pole = 1 / 3 if expr.endswith("3)") else 0
                self.assertLess(paths[0][-1][0], pole)
                self.assertGreater(paths[1][0][0], pole)
                self.assertGreater(gaps, 0)

    def test_table_validation(self):
        with self.assertRaisesRegex(FormaError, "E_SHAPE"):
            Session().submit("table(x:[1],y:[1,2])")
        with self.assertRaisesRegex(FormaError, "E_NAME"):
            Session().submit('plot(table(x:[1]),x:"x",y:"missing")')

    @unittest.skipUnless(find_spec("matplotlib"), "requires the plots extra")
    def test_render(self):
        with TemporaryDirectory() as folder:
            s = Session(output_dir=folder, output=lambda _: None)
            s.submit((Path(__file__).parents[1] / "examples/box.forma").read_text())
            svg = Path(folder, "forma-1.svg").read_text(encoding="utf8")
            self.assertIn("Corner cut", svg)
            self.assertEqual(s.env["best"]["point"]["cut"].term, 2)
            self.assertEqual(s.env["best"]["objectives"]["capacity"].term, 128)
            self.assertEqual(s.env["best"]["status"], "optimal")
            s.submit(
                'chart := plot(table(t:[1,2],v:[2,3],g:["A","B"]),x:"t",y:"v",color:col("g")) + points() + facet("g")'
            )
            for ext, signature in [("png", b"\x89PNG"), ("pdf", b"%PDF")]:
                path = Path(folder, "chart." + ext)
                s.submit(f'save(chart,"{path.as_posix()}")')
                self.assertTrue(path.read_bytes().startswith(signature))
