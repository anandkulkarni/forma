import math
import unittest

from forma.runtime import Session
from forma.syntax import FormaError
from forma.values import show


DECAY = """
symbol t: Real
unknown y(t: Real): Real
decay := ode(diff(y(t),t)=-2*y(t),y,t in interval(0,4),[y(0)=3])
"""

ROD = """
symbol x: Real, t: Real, k: Real
unknown u(x: Real,t: Real): Real
D(t,k) := k*(1+cos(t))/pi^2
rod := assuming k>0 {
    pde(diff(u(x,t),t)=D(t,k)*diff(u(x,t),x,2),u,
        [x in interval(0,1), t in interval(0,1)],
        [u(0,t)=0, u(1,t)=0, u(x,0)=sin(pi*x)])
}
"""


class DifferentialTests(unittest.TestCase):
    def test_decay(self):
        s = Session()
        s.submit(DECAY + "a:=solve(decay)")
        self.assertEqual(show(s.submit("a.solution(0)")), "3")
        self.assertEqual(show(s.submit("a.solution(1)")), "3*exp(-2)")
        with self.assertRaisesRegex(FormaError, "E_DOMAIN"):
            s.submit("a.solution(5)")

    def test_rk4(self):
        s = Session()
        s.submit(DECAY + 'a:=numeric(solve(decay,method:"rk4",step:3/100))')
        self.assertAlmostEqual(float(s.submit("a.solution(4)").term), 3 * math.exp(-8), delta=1e-8)
        self.assertEqual(s.submit("info(a.solution(4)).sample"), "node")
        self.assertEqual(s.submit("info(a.solution(1)).sample"), "interpolated")
        with self.assertRaisesRegex(FormaError, "E_ARG"):
            s.submit('solve(decay,method:"rk4",step:0)')

    def test_heat_eigenmode(self):
        s = Session()
        s.submit(ROD + "a:=solve(rod)")
        self.assertEqual(s.submit("a.residual").term, 0)
        self.assertEqual(s.submit("a.trace.conditionsChecked"), 3)
        self.assertEqual(show(s.submit("a.solution(0,1)")), "0 where k > 0")
        self.assertEqual(show(s.submit("a.solution(1/2,0)")), "1 where k > 0")
        r = s.submit("numeric(solve(rod))")
        self.assertEqual(r["termination"], "unsupported")
        self.assertNotIn("solution", r)

    def test_missing_boundary(self):
        r = Session().submit(ROD.replace("u(1,t)=0,", "") + "solve(rod)")
        self.assertEqual(r["termination"], "unsupported")
