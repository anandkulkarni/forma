import os
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from forma.preview import choose_target, sixel
from forma.runtime import Session
from forma.syntax import FormaError

PLOT = "symbol x: Real; f := plot(x*(12-2*x)^2, x in interval(0,6))"


class PreviewTests(unittest.TestCase):
    def test_modes(self):
        with patch.dict(os.environ, {"WT_SESSION": "session"}, clear=True):
            self.assertEqual(choose_target("auto", True), "terminal")
            self.assertEqual(choose_target("auto", False), "text")
            self.assertEqual(choose_target("terminal", False), "text")
            self.assertEqual(choose_target("text", True), "text")
            self.assertEqual(choose_target("viewer", False), "viewer")
        with patch.dict(os.environ, {"DISPLAY": ":1"}, clear=True):
            self.assertEqual(choose_target("auto", True), "viewer")

    def test_show_is_an_effect(self):
        s = Session(output=self.fail)
        s.submit(PLOT)
        s.submit("show(f)", mode="check")
        self.assertIn("show", s.submit("check(show(f)).effects"))
        with self.assertRaisesRegex(FormaError, "E_EFFECT"):
            s.submit("g(x) := show(x)")
        for source, code in (
            ('show(f, target:"bad")', "E_ARG"),
            ("show(f, width:10)", "E_ARG"),
            ("show(3)", "E_TYPE"),
        ):
            with self.assertRaisesRegex(FormaError, code):
                s.submit(source)

    @unittest.skipUnless(find_spec("matplotlib"), "plots extra")
    def test_redirected_text_and_viewer(self):
        with TemporaryDirectory() as tmp, patch("forma.preview.open_viewer") as launch:
            s = Session(output_dir=tmp)
            s.submit(PLOT)
            with redirect_stdout(StringIO()) as out:
                s.submit('show(f, target:"terminal"); show(f)')
                self.assertNotIn("\x1b", out.getvalue())
                self.assertIn("gaps 0", out.getvalue())
                self.assertFalse(list(Path(tmp).iterdir()))
                launch.assert_not_called()
                s.submit('show(f, target:"viewer", width:400, height:200)')
                path = launch.call_args.args[0]
                self.assertEqual(path.parent, Path(tmp).resolve())
                self.assertTrue(path.read_bytes().startswith(b"\x89PNG"))
                launch.side_effect = OSError("unavailable")
                with self.assertRaisesRegex(FormaError, "E_IO"):
                    s.submit('show(f, target:"viewer")')
                with patch("forma.preview.choose_target", return_value="viewer"):
                    s.submit("show(f)")
                self.assertEqual(out.getvalue().count("gaps 0"), 3)

    @unittest.skipUnless(find_spec("matplotlib"), "plots extra")
    def test_sixel_bands_and_automatic_terminal(self):
        from PIL import Image

        payload = sixel(Image.new("RGB", (8, 7), "red"))
        self.assertTrue(payload.startswith('\x1bP0;0;0q"1;1;8;7'))
        self.assertIn(";2;100;0;0", payload)
        self.assertIn("!8~$-", payload)
        self.assertTrue(payload.endswith("!8@$\x1b\\"))
        with patch.dict(os.environ, {"WT_SESSION": "session"}), redirect_stdout(StringIO()) as out:
            with patch.object(out, "isatty", return_value=True):
                Session().submit(PLOT + "; show(f)")
            self.assertTrue(out.getvalue().startswith("\x1bP"))
            self.assertTrue(out.getvalue().endswith("\x1b\\\n"))
