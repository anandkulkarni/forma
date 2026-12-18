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

    def test_refinement_gap_disclosure(self):
        # High-frequency oscillation exhausts adaptive refinement budget and reports gaps > 0.
        s = Session()
        fig = s.submit("symbol x: Real; plot(sin(5000*x), x in interval(0, 1))")
        x, domain = fig.domains[0]
        paths, gaps = segments(fig.data, x.term, domain, None)
        self.assertGreater(len(paths), 0)
        self.assertGreater(gaps, 0)

    @unittest.skipUnless(find_spec("matplotlib"), "requires the plots extra")
    def test_single_var_histogram_guarded_fields_and_themes(self):
        with TemporaryDirectory() as folder:
            out = []
            s = Session(output_dir=folder, output=out.append)
            # Single-variable table histogram without y mapping.
            s.submit(
                'tbl := table(v: [1, 2, 2, 3, 3, 3, 4], g: ["A", "A", "B", "A", "B", "B", "A"]); '
                'h := plot(tbl, x: "v", color: col("g")) + histogram(bins: 4) + theme("minimal"); '
                "display(h)"
            )
            self.assertTrue(any("v / count" in line for line in out))
            # Missing y with non-histogram geometry raises E_ARG at render time.
            with self.assertRaisesRegex(FormaError, "E_ARG"):
                s.submit('display(plot(tbl, x: "v") + points())')

            # Guarded 2D field plots mask excluded regions and disclose omitted samples in gaps.
            out.clear()
            s.submit(
                "symbol x: Real, y: Real; "
                "f := heatmap(sqrt(1 - x^2 - y^2), x in interval(-1, 1), y in interval(-1, 1)); "
                "display(f)"
            )
            self.assertEqual(len(out), 1)
            self.assertNotIn("gaps 0", out[0])

            # Contour with pole guard 1/(x^2 + y^2) and classic theme + formula constant color.
            out.clear()
            s.submit(
                "c := contour(1/(x^2 + y^2), x in interval(-1, 1), y in interval(-1, 1)) "
                '+ theme("classic"); '
                'save(c, "' + Path(folder, "pole.svg").as_posix() + '")'
            )
            self.assertTrue(Path(folder, "pole.svg").exists())

            # Constant color on formula plot; col(...) on formula plot rejected.
            s.submit(
                'save(plot(sin(x), x in interval(0, 1), color: "crimson"), "'
                + Path(folder, "red.svg").as_posix()
                + '")'
            )
            self.assertTrue(Path(folder, "red.svg").exists())
            with self.assertRaisesRegex(FormaError, "E_TYPE"):
                s.submit('plot(sin(x), x in interval(0, 1), color: col("g"))')

            # Completely invalid 2D field domain raises E_DOMAIN.
            with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
                s.submit(
                    'save(heatmap(log(-1 - x^2 - y^2), x in interval(0, 1), y in interval(0, 1)), "'
                    + Path(folder, "empty.svg").as_posix()
                    + '")'
                )
