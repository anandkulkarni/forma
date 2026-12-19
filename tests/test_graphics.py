import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from forma.graphics import segments
from forma.runtime import Session
from forma.syntax import FormaError


class GraphicsTests(unittest.TestCase):
    def test_mesh_shape_and_material_checks(self):
        s = Session()
        s.submit("frames := [[[0,0,1],[1,0,0],[0,1,0]]]; tile := [[[0,0],[1,0],[0,1]]]")
        self.assertEqual(s.submit("beveledMesh(frames, tile)").kind, "mesh")
        for bad in ("tile, frames", "frames, tile, rise: -1", "frames, tile, fill: [2,0,0]"):
            with self.subTest(args=bad), self.assertRaises(FormaError):
                s.submit(f"beveledMesh({bad})")

    @unittest.skipUnless(find_spec("matplotlib"), "requires the plots extra")
    def test_version_15_spikey(self):
        # Compare with the v15 image from the Wolfram Function Repository.
        # https://resources.wolframcloud.com/FunctionRepository/resources/SpikeyData/
        import numpy as np
        from PIL import Image

        from forma.facets import geometry

        script = (Path(__file__).parents[1] / "examples/spikey.forma").read_text(encoding="utf8")
        s = Session()
        s.submit(script.split("show(fig")[0])
        self.assertEqual(len(s.env["frames"]), 60)
        self.assertEqual(len(s.env["tiles"]), 52)
        triangles, normals, count = geometry(s.env["fig"], None)
        self.assertEqual(count, 60 * 52)
        self.assertEqual(triangles.shape, (7 * count, 3, 3))
        self.assertTrue(np.isfinite(normals).all())
        # The full tile covers one unit square in the patch coordinates.
        tiles = np.reshape(s.env["fig"].data[1], (-1, 3, 2))
        self.assertAlmostEqual(abs(np.linalg.det(tiles[:, 1:] - tiles[:, :1])).sum(), 2)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "spikey.png"
            s.submit(f'save(fig, "{path.as_posix()}", width: 400, height: 400)')
            with Image.open(path) as image:
                pixels = np.asarray(image)
            self.assertEqual(pixels[0, 0, 3], 0)
            color = pixels[pixels[:, :, 3] == 255, :3]
            self.assertAlmostEqual(len(color) / 400**2, 0.47, delta=0.03)
            np.testing.assert_allclose(color.mean(0), [162, 21, 52], atol=8)
            self.assertLess(pixels[201, 201, 0], 155)

    def test_matlab_theme_is_surface_only_and_pure(self):
        s = Session(output=self.fail)
        s.submit("symbol x: Real, y: Real")
        s.submit("f := surface(x+y, x in interval(-1,1), y in interval(-1,1))")
        styled = s.submit('f + theme("matlab")')
        self.assertEqual(styled.layers[-1].arg, "matlab")
        self.assertFalse(s.env["f"].layers)
        with self.assertRaisesRegex(FormaError, "E_TYPE"):
            s.submit('plot(x, x in interval(-1,1)) + theme("matlab")')

    @unittest.skipUnless(find_spec("matplotlib"), "requires the plots extra")
    def test_matlab_membrane_lighting(self):
        from PIL import Image

        from forma.preview import text_plot

        source = (Path(__file__).parents[1] / "examples/membrane.forma").read_text(encoding="utf8")
        with TemporaryDirectory() as tmp:
            output = []
            s = Session(output=output.append, output_dir=tmp)
            s.submit(source)
            self.assertIn("gaps 0", output[-1])
            path = Path(tmp) / "membrane.png"
            s.submit(f'save(fig, "{path.as_posix()}", width: 554, height: 334)')
            # Check interior colors on the cyan wing, ridge, orange face and red edge.
            # Reference: final black-background figure in
            # https://www.mathworks.com/help/matlab/visualize/creating-the-matlab-logo.html
            with Image.open(path) as image:
                self.assertEqual(image.size, (554, 334))
                self.assertEqual(image.getpixel((5, 5))[:3], (0, 0, 0))
                for xy, expected in (
                    ((130, 194), (102, 191, 184)),
                    ((330, 90), (255, 214, 15)),
                    ((341, 215), (255, 134, 14)),
                    ((383, 180), (180, 39, 14)),
                ):
                    with self.subTest(point=xy):
                        for got, want in zip(image.getpixel(xy)[:3], expected):
                            self.assertAlmostEqual(got, want, delta=15)
                sketch = text_plot(image, 80, 30, ascii_only=True)
                self.assertIn("*", sketch)
                self.assertTrue(sketch.startswith(" "))

    @unittest.skipUnless(find_spec("matplotlib"), "requires the plots extra")
    def test_surface_branch_exclusions_and_missing_faces(self):
        with TemporaryDirectory() as tmp:
            output = []
            s = Session(output=output.append, output_dir=tmp)
            s.submit("symbol x: Real, y: Real")
            s.submit("z := if x < 0 then 0 else sqrt(x-1/2)")
            s.submit('f := surface(z, x in interval(-1,1), y in interval(-1,1)) + theme("matlab")')
            s.submit("display(f)")
            # Only 0 <= x < 1/2 is excluded, giving 50 columns on the 201-point grid.
            self.assertTrue(output[-1].endswith("gaps 10050"))
            with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
                s.submit(
                    'display(surface(sqrt(-x^2), x in interval(-1,1), y in interval(-1,1))'
                    ' + theme("matlab"))'
                )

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
        self.assertGreater(gaps, 0)
        self.assertEqual(len(paths), gaps + 1)

    def test_histogram_bins(self):
        with self.assertRaisesRegex(FormaError, "E_TYPE"):
            Session().submit("histogram(bins:3/2)")
        with self.assertRaisesRegex(FormaError, "E_ARG"):
            Session().submit("histogram(bins:0)")

    @unittest.skipUnless(find_spec("matplotlib"), "requires the plots extra")
    def test_field_guards_keep_small_nonzero_values(self):
        with TemporaryDirectory() as folder:
            out = []
            s = Session(output_dir=folder, output=out.append)
            s.submit("symbol x: Real, y: Real")
            for formula, gaps in (
                ("(x/10^16)/(x/10^16)", 0),
                ("(x-1/3)/(x-1/3)", 101),
            ):
                with self.subTest(formula=formula):
                    s.submit(
                        f"display(heatmap({formula}, x in interval(1/5,1), y in interval(0,1)))"
                    )
                    self.assertTrue(out[-1].endswith(f"gaps {gaps}"))
            s.submit("display(surface(1/(x-y), x in interval(0,1), y in interval(0,1)))")
            self.assertTrue(out[-1].endswith("gaps 101"))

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

            # The origin is the only pole in this square.
            out.clear()
            s.submit(
                "c := contour(1/(x^2 + y^2), x in interval(-1, 1), y in interval(-1, 1)) "
                '+ theme("classic"); display(c)'
            )
            self.assertTrue(out[-1].endswith("gaps 1"))

            # Constant color on formula plot; col(...) on formula plot rejected.
            s.submit(
                'save(plot(sin(x), x in interval(0, 1), color: "crimson"), "'
                + Path(folder, "red.svg").as_posix()
                + '")'
            )
            self.assertIn("#dc143c", Path(folder, "red.svg").read_text(encoding="utf8"))
            s.submit(
                'save(parametric([cos(x),sin(x)], x in interval(0,2*pi),color:"crimson"), "'
                + Path(folder, "circle.svg").as_posix()
                + '")'
            )
            self.assertIn("#dc143c", Path(folder, "circle.svg").read_text(encoding="utf8"))
            with self.assertRaisesRegex(FormaError, "E_TYPE"):
                s.submit('plot(sin(x), x in interval(0, 1), color: col("g"))')

            # Completely invalid 2D field domain raises E_DOMAIN.
            with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
                s.submit(
                    'save(heatmap(log(-1 - x^2 - y^2), x in interval(0, 1), y in interval(0, 1)), "'
                    + Path(folder, "empty.svg").as_posix()
                    + '")'
                )

    def test_periodic_poles_piecewise_and_step_discontinuities(self):
        import math

        s = Session()
        s.submit("symbol x: Real")

        # 1. tan(x) across [-2*pi, 2*pi] isolates all 4 asymptotes (-3pi/2, -pi/2, pi/2, 3pi/2).
        fig_tan = s.submit("plot(tan(x), x in interval(-2*pi, 2*pi))")
        x_sym, dom = fig_tan.domains[0]
        paths, gaps = segments(fig_tan.data, x_sym.term, dom, None)
        self.assertEqual(len(paths), 5)
        self.assertGreater(gaps, 0)
        poles = (-1.5 * math.pi, -0.5 * math.pi, 0.5 * math.pi, 1.5 * math.pi)
        for left_path, right_path, pole in zip(paths, paths[1:], poles):
            self.assertLess(left_path[-1][0], pole)
            self.assertGreater(right_path[0][0], pole)

        # 2. 1/sin(x) on [-pi, pi] splits cleanly at -pi, 0, pi into 2 paths.
        fig_csc = s.submit("plot(1/sin(x), x in interval(-pi, pi))")
        paths_csc, gaps_csc = segments(fig_csc.data, fig_csc.domains[0][0].term, fig_csc.domains[0][1], None)
        self.assertEqual(len(paths_csc), 2)
        self.assertLess(paths_csc[0][-1][0], 0.0)
        self.assertGreater(paths_csc[1][0][0], 0.0)
        self.assertGreater(gaps_csc, 0)

        # 3. log(sin(x)) on [0, 3*pi] isolates both positive periods (0, pi) and (2*pi, 3*pi).
        fig_ls = s.submit("plot(log(sin(x)), x in interval(0, 3*pi))")
        paths_ls, gaps_ls = segments(fig_ls.data, fig_ls.domains[0][0].term, fig_ls.domains[0][1], None)
        self.assertEqual(len(paths_ls), 2)
        self.assertLess(paths_ls[0][-1][0], math.pi)
        self.assertGreater(paths_ls[1][0][0], 2 * math.pi)
        self.assertGreater(gaps_ls, 0)

        # 4. Piecewise jump discontinuity splits at x = 0 with no vertical connector.
        fig_pw = s.submit("plot(if x < 0 then -1 else 1, x in interval(-2, 2))")
        paths_pw, gaps_pw = segments(fig_pw.data, fig_pw.domains[0][0].term, fig_pw.domains[0][1], None)
        self.assertEqual(len(paths_pw), 2)
        self.assertTrue(all(y == -1.0 for _, y in paths_pw[0]))
        self.assertTrue(all(y == 1.0 for _, y in paths_pw[1]))
        self.assertGreater(gaps_pw, 0)

        # 5. floor(x) and ceil(x) split cleanly at integer jump points.
        fig_fl = s.submit("plot(floor(x), x in interval(0, 3))")
        paths_fl, gaps_fl = segments(fig_fl.data, fig_fl.domains[0][0].term, fig_fl.domains[0][1], None)
        self.assertEqual(len(paths_fl), 3)
        for k, path in enumerate(paths_fl):
            self.assertTrue(all(y == float(k) for _, y in path))
        self.assertGreater(gaps_fl, 0)

        # 6. Infinitely many accumulating poles (tan(1/x) on [0, 1]) stay E_UNSUPPORTED.
        fig_acc = s.submit("plot(tan(1/x), x in interval(0, 1))")
        with self.assertRaisesRegex(FormaError, "E_UNSUPPORTED"):
            segments(fig_acc.data, fig_acc.domains[0][0].term, fig_acc.domains[0][1], None)

    @unittest.skipUnless(find_spec("matplotlib"), "requires the plots extra")
    def test_periodic_2d_field_pole_masking(self):
        with TemporaryDirectory() as folder:
            out = []
            s = Session(output_dir=folder, output=out.append)
            s.submit("symbol x: Real, y: Real")
            s.submit("display(heatmap(tan(x)*y, x in interval(0, pi), y in interval(-1, 1)))")
            # The vertical asymptote line x = pi/2 (101 y-samples) is explicitly masked.
            self.assertTrue(out[-1].endswith("gaps 101"))
