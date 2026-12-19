"""Single-function and coupled-system differential equations with residual and data checks."""

import math
from bisect import bisect_left
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import pairwise

import mpmath as mp
import sympy as sp
from sympy.core.function import AppliedUndef
from sympy.polys.polyerrors import BasePolynomialError
from sympy.solvers.ode.systems import dsolve_system

from .calculus import residual, variable
from .enclosure import IV, EnclosureUnsupported, eval_interval
from .runtime import Native
from .syntax import FormaError
from .values import integer, scalar, term

_ODE_NUMERICAL = ("rk4", "rk45", "trapezoidal")
_PDE_NUMERICAL = ("crank_nicolson", "leapfrog")
_ALLOWED_OPTIONS = {
    "auto": {"method", "backend"},
    "rk4": {"method", "backend", "step", "steps"},
    "rk45": {"method", "backend", "step", "atol", "rtol", "steps"},
    "trapezoidal": {"method", "backend", "step", "atol", "rtol", "steps"},
    "crank_nicolson": {"method", "backend", "step"},
    "leapfrog": {"method", "backend", "step"},
}

# Exact Dormand-Prince 5(4) Butcher tableau (Hairer, Norsett, Wanner, Table 5.2).
_DP_C = (
    Fraction(0),
    Fraction(1, 5),
    Fraction(3, 10),
    Fraction(4, 5),
    Fraction(8, 9),
    Fraction(1),
    Fraction(1),
)
_DP_A = (
    (),
    (Fraction(1, 5),),
    (Fraction(3, 40), Fraction(9, 40)),
    (Fraction(44, 45), Fraction(-56, 15), Fraction(32, 9)),
    (Fraction(19372, 6561), Fraction(-25360, 2187), Fraction(64448, 6561), Fraction(-212, 729)),
    (
        Fraction(9017, 3168),
        Fraction(-355, 33),
        Fraction(46732, 5247),
        Fraction(49, 176),
        Fraction(-5103, 18656),
    ),
    (
        Fraction(35, 384),
        Fraction(0),
        Fraction(500, 1113),
        Fraction(125, 192),
        Fraction(-2187, 6784),
        Fraction(11, 84),
    ),
)
_DP_E = (
    Fraction(71, 57600),
    Fraction(0),
    Fraction(-71, 16695),
    Fraction(71, 1920),
    Fraction(-17253, 339200),
    Fraction(22, 525),
    Fraction(-1, 40),
)


def problem(engine, name, pos, at, env):
    eq = engine.eval(pos[0], env)
    fn = engine.eval(pos[1], env)
    bindings = pos[2].args if pos[2].tag == "array" else (pos[2],)
    domains = tuple(engine.domain(b, env) for b in bindings)
    data = engine.eval(pos[3], env)
    if not isinstance(data, tuple):
        raise FormaError(at, "E_TYPE", "Expected an unknown function and a vector of conditions.")
    for v, _ in domains:
        variable(v, at)
    dom_vars = tuple(v for v, _ in domains)
    if isinstance(fn, Native):
        applied = fn.fn(*dom_vars).term
        return Problem(name, eq, applied, domains, data, names=(fn.label,))
    if isinstance(fn, tuple) and fn and all(isinstance(f, Native) for f in fn):
        applied = tuple(f.fn(*dom_vars).term for f in fn)
        if len({a.func for a in applied}) != len(applied):
            raise FormaError(at, "E_ARG", "Unknown functions must be distinct.")
        return Problem(name, eq, applied, domains, data, names=tuple(f.label for f in fn))
    raise FormaError(at, "E_TYPE", "Expected an unknown function and a vector of conditions.")


def unsupported(reason):
    return {
        "termination": "unsupported",
        "status": "unknown",
        "diagnostics": reason,
        "trace": {"kind": "unresolved", "reason": reason},
    }


def _limit_report(reason, trace):
    return {
        "termination": "limit",
        "status": "unknown",
        "diagnostics": reason,
        "trace": trace,
    }


def _parse_ode_tolerances(options, at):
    atol_sym = term(options.get("atol", scalar(sp.Rational(1, 10**9))), at)
    rtol_sym = term(options.get("rtol", scalar(sp.Rational(1, 10**6))), at)
    for val in (atol_sym, rtol_sym):
        if val.free_symbols or val.is_finite is not True or val.is_nonnegative is not True:
            raise FormaError(at, "E_ARG", "ODE tolerances must be finite and nonnegative.")
    if atol_sym == 0 and rtol_sym == 0:
        raise FormaError(at, "E_ARG", "At least one ODE tolerance must be positive.")
    return atol_sym, rtol_sym


def _parse_step_limit(options, default, at):
    if "steps" not in options:
        return default
    limit = integer(options["steps"], at)
    if limit <= 0:
        raise FormaError(at, "E_ARG", "ODE step limit must be a positive integer.")
    return limit


def _mp_frac(q):
    return mp.mpf(q.numerator) / mp.mpf(q.denominator)


def _extract_ode_conditions(conditions, applied, x, domain, order):
    """Parse initial/boundary conditions y(t0) = v or y^(k)(t0) = v within [lo, hi]."""
    func = applied.func
    ics = {}
    parsed = []
    for c in conditions:
        atoms = []
        for sub in c.atoms(sp.Subs):
            if (
                len(sub.variables) == 1
                and isinstance(sub.expr, sp.Derivative)
                and sub.expr.expr.func == func
                and sub.expr.expr.args == sub.variables
                and all(v == sub.variables[0] for v in sub.expr.variables)
            ):
                k = sub.expr.derivative_count
                if 1 <= k < order:
                    canonical = applied.diff(x, k).subs(x, sub.point[0])
                    atoms.append((k, sub.point[0], sub, canonical))
        # Direct evaluations y(t0) outside Subs(Derivative(...))
        stripped = c.xreplace({a[2]: sp.S.Zero for a in atoms})
        for call in stripped.atoms(func):
            if len(call.args) == 1 and not call.args[0].has(x, func):
                atoms.append((0, call.args[0], call, call))
        if len(atoms) != 1:
            return None, "supply explicit initial or boundary values for each condition"
        k, point, atom, canonical = atoms[0]
        if point.has(x, func):
            return None, "condition point must not depend on the independent variable"
        in_lo = (point >= domain.lo) is sp.true
        in_hi = (point <= domain.hi) is sp.true
        if not (in_lo and in_hi):
            return None, "condition point is outside the interval"
        coeff = c.coeff(atom)
        if coeff == 0 or coeff.has(x, func):
            return None, "condition must be linear in the unknown value"
        val = sp.simplify(-(c - coeff * atom) / coeff)
        if val.has(func, x) or sp.simplify(c - coeff * (atom - val)) != 0:
            return None, "initial or boundary value is not fixed"
        if canonical in ics:
            return None, "duplicate differential equation condition"
        ics[canonical] = val
        parsed.append((k, point, val))
    return (ics, parsed), None


def _match_pde_atom(c, func, x, t):
    """Identify a single PDE boundary or initial datum atom in residual c."""
    matches = []
    subs_nodes = []
    for sub in c.atoms(sp.Subs):
        if (
            len(sub.variables) == 1
            and isinstance(sub.expr, sp.Derivative)
            and sub.expr.derivative_count == 1
            and sub.expr.expr.func == func
            and len(sub.expr.expr.args) == 2
        ):
            v = sub.variables[0]
            arg0, arg1 = sub.expr.expr.args
            pt = sub.point[0]
            if sub.expr.variables == (v,) and not pt.has(x, t, func):
                if arg0 == v and arg1 == t:
                    matches.append(("ux", pt, sub))
                    subs_nodes.append(sub)
                elif arg1 == v and arg0 == x:
                    matches.append(("ut", pt, sub))
                    subs_nodes.append(sub)
    stripped = c.xreplace(dict.fromkeys(subs_nodes, sp.S.Zero))
    for call in stripped.atoms(func):
        if len(call.args) == 2:
            a0, a1 = call.args
            if a0 == x and not a1.has(x, t, func):
                matches.append(("u_t", a1, call))
            elif a1 == t and not a0.has(x, t, func):
                matches.append(("u_x", a0, call))
            else:
                return None, "boundary and initial conditions must specify an endpoint"
    if len(matches) != 1:
        return None, "supply explicit initial and boundary conditions"
    kind, pt, atom = matches[0]
    coeff = c.coeff(atom)
    if coeff.is_zero is not False or coeff.has(func):
        return None, "boundary and initial conditions must be explicit"
    val = sp.simplify(-(c - coeff * atom) / coeff)
    if val.has(func) or sp.simplify(c - coeff * (atom - val)) != 0:
        return None, "boundary and initial values must be explicit"
    return (kind, pt, val), None


def _extract_heat_conditions(conditions, applied, x, t, space, time):
    """Parse initial profile plus Dirichlet or Neumann boundaries for a 1D heat PDE."""
    if len(conditions) != 3:
        return None, "need an initial profile and both boundary conditions"
    func = applied.func
    profile = bc0 = bc1 = None
    for c in conditions:
        parsed, err = _match_pde_atom(c, func, x, t)
        if err is not None:
            return None, err
        kind, pt, val = parsed
        if kind == "u_t" and sp.simplify(pt - time.lo) == 0:
            if profile is not None:
                return None, "duplicate boundary or initial condition"
            profile = val
        elif kind in ("u_x", "ux") and sp.simplify(pt - space.lo) == 0:
            if bc0 is not None:
                return None, "duplicate boundary or initial condition"
            bc0 = ("dirichlet" if kind == "u_x" else "neumann", val)
        elif kind in ("u_x", "ux") and sp.simplify(pt - space.hi) == 0:
            if bc1 is not None:
                return None, "duplicate boundary or initial condition"
            bc1 = ("dirichlet" if kind == "u_x" else "neumann", val)
        else:
            return None, "need an initial profile and both boundary conditions"
    if profile is None or bc0 is None or bc1 is None:
        return None, "need an initial profile and both boundary conditions"
    if profile.has(t) or bc0[1].has(x) or bc1[1].has(x):
        return None, "invalid variable dependence in boundary or initial conditions"
    return (profile, bc0, bc1), None


def _extract_wave_conditions(conditions, applied, x, t, space, time):
    """Parse initial position, initial velocity, and Dirichlet or Neumann boundaries for 1D wave."""
    if len(conditions) != 4:
        return (
            None,
            "wave equation requires initial displacement, initial velocity and two boundaries",
        )
    func = applied.func
    profile = vel = bc0 = bc1 = None
    for c in conditions:
        parsed, err = _match_pde_atom(c, func, x, t)
        if err is not None:
            return None, err
        kind, pt, val = parsed
        if kind == "u_t" and sp.simplify(pt - time.lo) == 0:
            if profile is not None:
                return None, "duplicate boundary or initial condition"
            profile = val
        elif kind == "ut" and sp.simplify(pt - time.lo) == 0:
            if vel is not None:
                return None, "duplicate boundary or initial condition"
            vel = val
        elif kind in ("u_x", "ux") and sp.simplify(pt - space.lo) == 0:
            if bc0 is not None:
                return None, "duplicate boundary or initial condition"
            bc0 = ("dirichlet" if kind == "u_x" else "neumann", val)
        elif kind in ("u_x", "ux") and sp.simplify(pt - space.hi) == 0:
            if bc1 is not None:
                return None, "duplicate boundary or initial condition"
            bc1 = ("dirichlet" if kind == "u_x" else "neumann", val)
        else:
            return (
                None,
                "wave equation requires initial displacement, initial velocity and two boundaries",
            )
    if profile is None or vel is None or bc0 is None or bc1 is None:
        return (
            None,
            "wave equation requires initial displacement, initial velocity and two boundaries",
        )
    if profile.has(t) or vel.has(t) or bc0[1].has(x) or bc1[1].has(x):
        return None, "invalid variable dependence in boundary or initial conditions"
    return (profile, vel, bc0, bc1), None


def _extract_laplace_conditions(conditions, applied, x, y, dx_dom, dy_dom):
    """Parse four Dirichlet boundary conditions on [x0, x1] x [y0, y1]."""
    if len(conditions) != 4:
        return None, "Laplace equation on a rectangle requires four Dirichlet boundary conditions"
    func = applied.func
    left = right = bot = top = None
    for c in conditions:
        parsed, err = _match_pde_atom(c, func, x, y)
        if err is not None:
            return None, err
        kind, pt, val = parsed
        if kind == "u_x" and sp.simplify(pt - dx_dom.lo) == 0:
            if left is not None:
                return None, "duplicate boundary condition"
            left = val
        elif kind == "u_x" and sp.simplify(pt - dx_dom.hi) == 0:
            if right is not None:
                return None, "duplicate boundary condition"
            right = val
        elif kind == "u_t" and sp.simplify(pt - dy_dom.lo) == 0:
            if bot is not None:
                return None, "duplicate boundary condition"
            bot = val
        elif kind == "u_t" and sp.simplify(pt - dy_dom.hi) == 0:
            if top is not None:
                return None, "duplicate boundary condition"
            top = val
        else:
            return (
                None,
                "Laplace equation on a rectangle requires four Dirichlet boundary conditions",
            )
    if any(v is None for v in (left, right, bot, top)):
        return None, "Laplace equation on a rectangle requires four Dirichlet boundary conditions"
    if left.has(x) or right.has(x) or bot.has(y) or top.has(y):
        return None, "invalid variable dependence in Laplace boundary conditions"
    return (left, right, bot, top), None


def _steady_state(x, x0, x1, bc0, bc1, t):
    """Construct a linear steady-state solution u'' = 0 matching constant BCs, if one exists."""
    k0, v0 = bc0
    k1, v1 = bc1
    if v0.has(t) or v1.has(t):
        return None
    length = x1 - x0
    if k0 == "dirichlet" and k1 == "dirichlet":
        return sp.simplify(v0 + (v1 - v0) * (x - x0) / length)
    if k0 == "dirichlet" and k1 == "neumann":
        return sp.simplify(v0 + v1 * (x - x0))
    if k0 == "neumann" and k1 == "dirichlet":
        return sp.simplify(v1 + v0 * (x - x1))
    if sp.simplify(v0 - v1) == 0:
        return sp.simplify(v0 * (x - x0))
    return None


def _bc_zero(piece, x, pt, kind):
    val = piece.subs(x, pt) if kind == "dirichlet" else piece.diff(x).subs(x, pt)
    return sp.simplify(val) == 0


def _eigenmodes(expr, x, x0, x1, k0="dirichlet", k1="dirichlet"):
    """Decompose expr into a finite sum of homogeneous spatial eigenmodes on [x0, x1]."""
    simplified = sp.simplify(expr)
    if simplified == 0:
        return []
    # Try whole expression as a single eigenmode first.
    rate = sp.simplify(simplified.diff(x, 2) / simplified)
    if (
        not rate.has(x)
        and sp.simplify(simplified.diff(x, 2) - rate * simplified) == 0
        and _bc_zero(simplified, x, x0, k0)
        and _bc_zero(simplified, x, x1, k1)
    ):
        return [(simplified, rate)]
    # Otherwise try expanding into additive eigenmode terms.
    terms = sp.Add.make_args(sp.expand(expr))
    if len(terms) <= 1:
        return None
    modes = []
    for piece in terms:
        if piece == 0:
            continue
        r = sp.simplify(piece.diff(x, 2) / piece)
        if (
            r.has(x)
            or sp.simplify(piece.diff(x, 2) - r * piece) != 0
            or not _bc_zero(piece, x, x0, k0)
            or not _bc_zero(piece, x, x1, k1)
        ):
            return None
        modes.append((piece, r))
    return modes


def _coefficient_bounds(expr, domains):
    """Bound a represented mesh coefficient throughout space and time, including between nodes."""

    def represented(value):
        return value.xreplace({v: sp.Rational(v) for v in value.atoms(sp.Float)})

    try:
        boxes = {}
        zero = IV(Fraction(0), Fraction(0))
        for var, interval in domains:
            lo = eval_interval(represented(interval.lo), None, zero).lo
            hi = eval_interval(represented(interval.hi), None, zero).hi
            boxes[var.term] = IV(lo, hi)
        bounds = eval_interval(represented(expr), None, boxes)
        if bounds.lo < 0 or not math.isfinite(float(bounds.hi)):
            return None
        return bounds
    except (EnclosureUnsupported, ArithmeticError, ValueError, TypeError):
        return None


def _pde_mesh(space, time, nx):
    """Require distinct binary64 coordinates and a representable second difference."""
    x_lo, x_hi = float(space.lo.evalf()), float(space.hi.evalf())
    t_lo, t_hi = float(time.lo.evalf()), float(time.hi.evalf())
    dx = (x_hi - x_lo) / nx
    if not (
        dx > 0
        and 0 < dx * dx < math.inf
        and math.isfinite(1.0 / (dx * dx))
        and 0 < t_hi - t_lo < math.inf
    ):
        return None
    grid = [x_lo + i * dx for i in range(nx)] + [x_hi]
    if any(a >= b for a, b in pairwise(grid)):
        return None
    exact = [space.lo + (space.hi - space.lo) * sp.Rational(i, nx) for i in range(nx + 1)]
    return exact, grid, dx, t_lo, t_hi


def _time_grid(domain, options, at, limit, cfl_rate=0.0, *, default_steps=24):
    """Build exact times, then validate the actual gaps used in binary64."""
    span = domain.hi - domain.lo
    duration = float(span.evalf())
    if not 0 < duration < math.inf or not math.isfinite(cfl_rate):
        return None
    if "step" in options:
        step = term(options["step"], at)
        if step.free_symbols or step.is_positive is not True or step.is_finite is not True:
            raise FormaError(at, "E_ARG", "PDE time step must be finite and positive.")
        dt = float(step.evalf())
        if not 0 < dt < math.inf or duration / dt > limit + 1:
            return None
        nt = max(1, int(sp.ceiling(span / step)))
    else:
        required = duration * cfl_rate / 0.45
        if required > limit:
            return None
        nt = max(default_steps, math.ceil(required))
        step = span / nt
    if nt > limit:
        return None
    exact = [domain.lo + k * step for k in range(nt)] + [domain.hi]
    times = [float(time.evalf()) for time in exact]
    if any(not 0 < b - a < math.inf or (b - a) * cfl_rate > 1 + 1e-12 for a, b in pairwise(times)):
        return None
    return exact, times


def _thomas_solve(lower, diag, upper, rhs):
    """Solve a strictly diagonally dominant tridiagonal system in O(n)."""
    n = len(rhs)
    if n == 0:
        return []
    c_star = [0.0] * n
    d_star = [0.0] * n
    denom = diag[0]
    if denom == 0.0:
        return None
    c_star[0] = upper[0] / denom if n > 1 else 0.0
    d_star[0] = rhs[0] / denom
    for i in range(1, n):
        denom = diag[i] - lower[i] * c_star[i - 1]
        if denom == 0.0:
            return None
        c_star[i] = upper[i] / denom if i < n - 1 else 0.0
        d_star[i] = (rhs[i] - lower[i] * d_star[i - 1]) / denom
    out = [0.0] * n
    out[n - 1] = d_star[n - 1]
    for i in range(n - 2, -1, -1):
        out[i] = d_star[i] - c_star[i] * out[i + 1]
    return out


@dataclass(frozen=True)
class Problem:
    kind: str
    equation: object
    applied: object
    domains: tuple
    data: tuple
    guards: tuple = ()
    names: tuple = ()

    def with_guard(self, p):
        return replace(self, guards=(*self.guards, p))

    def solve(self, engine, options, at):
        method = options.get("method", "auto")
        backend = options.get("backend", "auto")
        if method not in _ALLOWED_OPTIONS:
            return unsupported("unsupported differential equation method")
        if options.keys() - _ALLOWED_OPTIONS[method]:
            return unsupported("incompatible differential equation options")
        if (self.kind == "ode" and method in _PDE_NUMERICAL) or (
            self.kind == "pde" and method in _ODE_NUMERICAL
        ):
            return unsupported("unsupported differential equation method")
        if backend not in ("auto", "sympy" if method == "auto" else "forma"):
            return unsupported("incompatible differential equation method and backend")
        if method != "auto" and engine.mode == "exact":
            raise FormaError(at, "E_MODE", "A numerical stepper conflicts with exact evaluation.")
        if isinstance(self.applied, tuple):
            return self._solve_system(engine, options, at, method)
        if (
            isinstance(self.equation, tuple)
            or self.equation.guards
            or any(c.guards for c in self.data)
        ):
            return unsupported("requires one equation and total expressions")
        variables = tuple(v.term for v, _ in self.domains)
        if len(set(variables)) != len(variables):
            raise FormaError(at, "E_ARG", "Independent variables must be distinct.")
        eq = residual(self.equation, at)
        conditions = [residual(c, at) for c in self.data]
        if eq.atoms(AppliedUndef) - {self.applied} or any(
            f.func != self.applied.func for c in conditions for f in c.atoms(AppliedUndef)
        ):
            return unsupported("requires one local unknown function")
        endpoints = [v for _, d in self.domains for v in (d.lo, d.hi)]
        params = set().union(*(e.free_symbols for e in [eq, *conditions, *endpoints])) - set(
            variables
        )
        if params and (method != "auto" or engine.mode == "numeric"):
            return unsupported("numerical solution needs concrete parameters")
        order = None
        if self.kind == "ode" and len(variables) == 1:
            (x,) = variables
            derivs = [
                d
                for d in eq.atoms(sp.Derivative)
                if d.expr == self.applied and all(v == x for v in d.variables)
            ]
            if not derivs or any(
                d.expr == self.applied and not all(v == x for v in d.variables)
                for d in eq.atoms(sp.Derivative)
            ):
                return unsupported("expected an ordinary differential equation in the unknown")
            order = max(d.derivative_count for d in derivs)
            if len(conditions) != order:
                if order == 1:
                    return unsupported("supply one initial condition for a first order equation")
                return unsupported(
                    f"supply {order} initial or boundary conditions for an order-{order} equation"
                )
            extracted, error = _extract_ode_conditions(
                conditions, self.applied, x, self.domains[0][1], order
            )
            if error is not None:
                return unsupported(error)
            ics, parsed = extracted
            top = self.applied.diff(x, order)
            coeff = eq.coeff(top)
            explicit = coeff.is_zero is False and not coeff.has(top)
            rhs = sp.simplify(-(eq - coeff * top) / coeff) if explicit else None
            if rhs is not None and rhs.has(top):
                explicit = False
            if order == 1 and (not explicit or rhs.has(sp.Derivative)):
                return unsupported("expected an explicit first order equation")
            if method in _ODE_NUMERICAL:
                if not explicit:
                    return unsupported(f"{method} requires an explicit highest derivative")
                if coeff.is_zero is not False:
                    if coeff.has(AppliedUndef, sp.Derivative) or coeff.free_symbols - {x}:
                        return unsupported("cannot establish a nonzero leading coefficient")
                    try:
                        zeros = sp.solveset(
                            coeff, x, domain=sp.Interval(self.domains[0][1].lo, self.domains[0][1].hi)
                        )
                    except (NotImplementedError, ValueError, BasePolynomialError):
                        return unsupported("cannot establish a nonzero leading coefficient")
                    if zeros is not sp.EmptySet:
                        return unsupported("singular leading coefficient on the requested interval")
                start = self.domains[0][1].lo
                by_order = {k: val for k, pt, val in parsed if sp.simplify(pt - start) == 0}
                if len(by_order) != order or set(by_order) != set(range(order)):
                    return unsupported(
                        f"{method} requires initial conditions for orders 0 through order-1 at the start"
                    )
                init_vals = [by_order[k] for k in range(order)]
                return self._integrate_scalar(engine, rhs, x, init_vals, options, at, method)
            inexact_ode = (
                self.equation.approximate
                or any(c.approximate for c in self.data)
                or self.domains[0][1].approximate
            )
            dom0 = self.domains[0][1]
            is_two_point_bvp = (
                order == 2
                and len(parsed) == 2
                and dom0.lo != dom0.hi
                and any(sp.simplify(pt - dom0.lo) == 0 for _, pt, _ in parsed)
                and any(sp.simplify(pt - dom0.hi) == 0 for _, pt, _ in parsed)
            )
            can_bvp = (
                is_two_point_bvp
                and explicit
                and not params
                and engine.mode != "exact"
                and backend == "auto"
                and method == "auto"
            )
            if inexact_ode and is_two_point_bvp and not can_bvp:
                return unsupported("approximate boundary data require a numerical BVP solver")
            if inexact_ode and can_bvp:
                from .bvp import solve_ode_bvp

                return solve_ode_bvp(
                    self, engine, rhs, coeff, x, parsed, at, reason="approximate inputs"
                )
            valid = []
            try:
                skip_dsolve = False
                if order == 2:
                    raw_hints = sp.classify_ode(eq, self.applied)
                    closed_hints = [
                        h
                        for h in raw_hints
                        if not h.endswith("_Integral")
                        and h
                        not in (
                            "2nd_nonlinear_autonomous_conserved",
                            "2nd_power_series_ordinary",
                            "2nd_power_series_regular",
                        )
                    ]
                    skip_dsolve = not closed_hints
                if not skip_dsolve:
                    solution = sp.dsolve(eq, self.applied, ics=ics)
                    candidates = solution if isinstance(solution, list) else [solution]
                    for item in candidates:
                        if (
                            isinstance(item, sp.Equality)
                            and item.lhs == self.applied
                            and not item.rhs.has(sp.Integral, sp.Order)
                        ):
                            valid.append(item.rhs)
            except (NotImplementedError, ValueError):
                pass
            if not valid:
                if can_bvp:
                    from .bvp import solve_ode_bvp

                    return solve_ode_bvp(
                        self,
                        engine,
                        rhs,
                        coeff,
                        x,
                        parsed,
                        at,
                        reason="no explicit symbolic solution",
                    )
                return unsupported("no explicit symbolic solution")
            if len(valid) > 1:
                # Filter branches against all residual & condition checks; require unique branch.
                verified = [
                    cand
                    for cand in valid
                    if self._check_symbolic(cand, variables, eq, conditions, params)
                ]
                if len(verified) != 1:
                    return unsupported("no unique explicit symbolic solution")
                result = verified[0]
            else:
                result = valid[0]
            route = "dsolve"
        elif self.kind == "pde" and len(variables) == 2:
            x, t = variables
            uxx, ut, utt = (
                self.applied.diff(x, 2),
                self.applied.diff(t),
                self.applied.diff(t, 2),
            )
            space, time = [d for _, d in self.domains]
            if space.lo == space.hi or time.lo == time.hi:
                return unsupported("PDE requires nondegenerate intervals")
            if space.guards or time.guards:
                return unsupported("PDE domains require unconditional endpoints")
            inexact = (
                self.equation.approximate
                or any(c.approximate for c in self.data)
                or space.approximate
                or time.approximate
            )
            if inexact and (engine.mode == "exact" or backend == "sympy" or params):
                return unsupported("approximate PDE data require a concrete numerical problem")
            if eq.coeff(ut).is_zero is False and eq.coeff(utt) == 0:
                if method == "leapfrog":
                    return unsupported("method leapfrog applies to 1D wave equations")
                diffusivity = sp.simplify(-eq.coeff(uxx) / eq.coeff(ut))
                if (
                    diffusivity.has(AppliedUndef, sp.Derivative)
                    or sp.simplify(eq - eq.coeff(ut) * (ut - diffusivity * uxx)) != 0
                ):
                    from .parabolic import solve_parabolic_1d

                    return solve_parabolic_1d(
                        self, engine, eq, conditions, x, t, space, time, params, options, at
                    )
                extracted, error = _extract_heat_conditions(
                    conditions, self.applied, x, t, space, time
                )
                if error is not None:
                    return unsupported(error)
                profile, bc0, bc1 = extracted
                k0, v0 = bc0
                k1, v1 = bc1
                p0 = profile if k0 == "dirichlet" else profile.diff(x)
                p1 = profile if k1 == "dirichlet" else profile.diff(x)
                c0 = sp.simplify(p0.subs(x, space.lo) - v0.subs(t, time.lo))
                c1 = sp.simplify(p1.subs(x, space.hi) - v1.subs(t, time.lo))
                if c0.is_zero is False or c1.is_zero is False:
                    return unsupported(
                        "initial and boundary conditions are incompatible at a corner"
                    )
                if method == "crank_nicolson" or inexact:
                    return self.crank_nicolson(
                        engine,
                        diffusivity,
                        x,
                        t,
                        bc0,
                        bc1,
                        profile,
                        options,
                        at,
                        reason="approximate inputs" if inexact else "requested",
                    )
                result = None
                if not diffusivity.has(x) and c0 == 0 and c1 == 0:
                    steady = _steady_state(x, space.lo, space.hi, bc0, bc1, t)
                    if steady is not None:
                        modes = _eigenmodes(profile - steady, x, space.lo, space.hi, k0, k1)
                        if modes is not None:
                            integral = sp.integrate(diffusivity, (t, time.lo, t))
                            if not integral.has(sp.Integral):
                                transient = sum(
                                    (
                                        piece * sp.exp(sp.simplify(rate * integral))
                                        for piece, rate in modes
                                    ),
                                    sp.S.Zero,
                                )
                                result = sp.simplify(steady + transient)
                                route = "separation of variables"
                if result is None:
                    if engine.mode != "exact" and not params and backend == "auto":
                        return self.crank_nicolson(
                            engine,
                            diffusivity,
                            x,
                            t,
                            bc0,
                            bc1,
                            profile,
                            options,
                            at,
                            reason="no exact separation-of-variables solution",
                        )
                    return unsupported("no closed separation-of-variables solution")
            elif eq.coeff(utt).is_zero is False and eq.coeff(ut) == 0:
                c_tt = eq.coeff(utt)
                c_xx = eq.coeff(uxx)
                ratio = sp.simplify(-c_xx / c_tt)
                rem = sp.simplify(eq - c_tt * (utt - ratio * uxx))
                if (
                    c_tt.has(AppliedUndef, sp.Derivative)
                    or ratio.has(AppliedUndef, sp.Derivative)
                    or rem.has(AppliedUndef, sp.Derivative)
                ):
                    return unsupported("expected a 1D wave, 2D Laplace or 2D Poisson equation")
                if sp.simplify(ratio + 1) == 0:
                    # 2D Laplace or Poisson equation u_xx + u_yy = source on [x0, x1] x [y0, y1].
                    source = sp.simplify(-rem / c_tt)
                    if method != "auto":
                        return unsupported(
                            "numerical time stepping does not apply to elliptic PDEs"
                        )
                    extracted, error = _extract_laplace_conditions(
                        conditions, self.applied, x, t, space, time
                    )
                    if error is not None:
                        return unsupported(error)
                    from .elliptic import solve_elliptic_fd, solve_elliptic_symbolic

                    result = None
                    if not inexact:
                        result = solve_elliptic_symbolic(
                            self, x, t, space, time, source, *extracted
                        )
                    if result is not None:
                        route = "separation of variables" if source == 0 else "elliptic exact"
                    elif engine.mode != "exact" and not params and backend == "auto":
                        return solve_elliptic_fd(
                            self,
                            engine,
                            x,
                            t,
                            space,
                            time,
                            source,
                            extracted,
                            at,
                            reason="approximate inputs"
                            if inexact
                            else "no closed elliptic solution",
                        )
                    else:
                        return unsupported("no closed elliptic PDE solution")
                elif rem != 0:
                    return unsupported("expected a 1D wave, 2D Laplace or 2D Poisson equation")
                else:
                    # 1D Wave equation u_tt = c^2 * u_xx.
                    if method == "crank_nicolson":
                        return unsupported("method crank_nicolson applies to 1D heat equations")
                    c2 = ratio
                    c2_pos = sp.refine(c2 > 0, sp.And(*self.guards)) if self.guards else (c2 > 0)
                    if c2_pos is sp.false:
                        return unsupported("wave equation requires positive squared wave speed")
                    extracted, error = _extract_wave_conditions(
                        conditions, self.applied, x, t, space, time
                    )
                    if error is not None:
                        return unsupported(error)
                    profile, vel, bc0, bc1 = extracted
                    k0, v0 = bc0
                    k1, v1 = bc1
                    p0 = profile if k0 == "dirichlet" else profile.diff(x)
                    p1 = profile if k1 == "dirichlet" else profile.diff(x)
                    q0 = vel if k0 == "dirichlet" else vel.diff(x)
                    q1 = vel if k1 == "dirichlet" else vel.diff(x)
                    c0 = sp.simplify(p0.subs(x, space.lo) - v0.subs(t, time.lo))
                    c1 = sp.simplify(p1.subs(x, space.hi) - v1.subs(t, time.lo))
                    vc0 = sp.simplify(q0.subs(x, space.lo) - v0.diff(t).subs(t, time.lo))
                    vc1 = sp.simplify(q1.subs(x, space.hi) - v1.diff(t).subs(t, time.lo))
                    if any(chk.is_zero is False for chk in (c0, c1, vc0, vc1)):
                        return unsupported(
                            "initial and boundary conditions are incompatible at a corner"
                        )
                    if method == "leapfrog" or inexact:
                        return self.leapfrog(
                            engine,
                            c2,
                            x,
                            t,
                            bc0,
                            bc1,
                            profile,
                            vel,
                            options,
                            at,
                            reason="approximate inputs" if inexact else "requested",
                        )
                    result = None
                    if not c2.has(x, t) and c0 == 0 and c1 == 0 and vc0 == 0 and vc1 == 0:
                        steady = _steady_state(x, space.lo, space.hi, bc0, bc1, t)
                        if steady is not None:
                            disp_modes = _eigenmodes(
                                profile - steady, x, space.lo, space.hi, k0, k1
                            )
                            vel_modes = _eigenmodes(vel, x, space.lo, space.hi, k0, k1)
                            if disp_modes is not None and vel_modes is not None:
                                result = self._assemble_wave(
                                    steady, disp_modes, vel_modes, c2, t, time.lo, c2_pos
                                )
                                if result is not None:
                                    route = "separation of variables"
                    if result is None:
                        if engine.mode != "exact" and not params and backend == "auto":
                            return self.leapfrog(
                                engine,
                                c2,
                                x,
                                t,
                                bc0,
                                bc1,
                                profile,
                                vel,
                                options,
                                at,
                                reason="no exact separation-of-variables solution",
                            )
                        return unsupported("no closed separation-of-variables wave solution")
            else:
                return unsupported("expected a 1D heat, 1D wave or 2D Laplace equation")
        elif self.kind == "pde" and len(variables) == 3:
            from .pde2d import solve_pde_2d

            return solve_pde_2d(self, engine, eq, conditions, variables, params, options, at)
        else:
            return unsupported("unsupported differential equation class")
        if not self._check_symbolic(result, variables, eq, conditions, params):
            return unsupported("candidate failed the residual or boundary checks")
        for v, d in self.domains:
            try:
                interval = sp.Interval(d.lo, d.hi)
                if (
                    interval.is_subset(
                        sp.calculus.util.continuous_domain(result, v.term, sp.S.Reals)
                    )
                    is not True
                ):
                    return unsupported("candidate does not cover the domain")
            except NotImplementedError:
                return unsupported("could not establish the solution domain")

        def evaluate(*args):
            guards = self.check_domain(args, at)
            expr = result.subs(dict(zip(variables, [a.term for a in args])), simultaneous=True)
            return scalar(expr, *args, guards=(*guards, *self.guards), at=at)

        trace = {
            "method": route,
            "backend": "sympy",
            "sympy": sp.__version__,
            "kind": "symbolic" if params else "exact",
            "conditionsChecked": len(conditions),
        }
        if order is not None and order > 1:
            trace["order"] = order
        return {
            "termination": "completed",
            "status": "solved",
            "solution": Native(evaluate),
            "expression": scalar(result, guards=self.guards),
            "residual": scalar(0),
            "trace": trace,
        }

    def _check_symbolic(self, candidate, variables, eq, conditions, params):
        if candidate.has(sp.Integral) or candidate.free_symbols - set(variables) - params:
            return False

        def substitute(expr):
            replaced = expr.replace(
                lambda node: node.func == self.applied.func,
                lambda node: candidate.subs(dict(zip(variables, node.args)), simultaneous=True),
            )
            evaluated = replaced.doit()
            if self.guards:
                evaluated = sp.refine(evaluated, sp.And(*self.guards))
            return sp.simplify(evaluated)

        return all(substitute(e) == 0 for e in [eq, *conditions])

    def check_domain(self, args, at):
        if len(args) != len(self.domains):
            raise FormaError(at, "E_ARG", "Supply one argument per independent variable.")
        guards = []
        for value, (_, domain) in zip(args, self.domains):
            t = term(value, at)
            ok = sp.And(t >= domain.lo, t <= domain.hi)
            if ok is sp.false:
                raise FormaError(at, "E_DOMAIN", "Outside the solution domain.")
            guards.append(ok)
        return guards

    def _integrate_scalar(self, engine, rhs, x, init_vals, options, at, method):
        order = len(init_vals)
        state_syms = [sp.Dummy(f"y{k}", real=True) for k in range(order)]
        # Replace highest-order derivatives first so lower orders do not clash.
        subs_expr = rhs
        for k in range(order - 1, 0, -1):
            subs_expr = subs_expr.xreplace({self.applied.diff(x, k): state_syms[k]})
        subs_expr = subs_expr.xreplace({self.applied: state_syms[0]})
        if subs_expr.has(AppliedUndef, sp.Derivative, sp.Subs):
            return unsupported(f"{method} needs an explicit first-order system")
        return self._integrate_system(
            engine, [*state_syms[1:], subs_expr], x, state_syms, init_vals, options, at, method
        )

    def _assemble_wave(self, steady, disp_modes, vel_modes, c2, t, t0, c2_pos):
        total = steady
        dt_expr = t - t0
        for piece, rate in disp_modes:
            if rate == 0:
                total += piece
                continue
            if (rate < 0) is not sp.true:
                return None
            omega = sp.sqrt(-c2 * rate)
            if self.guards:
                omega = sp.refine(omega, sp.And(*self.guards))
            omega = sp.simplify(omega)
            total += piece * sp.cos(omega * dt_expr)
        for piece, rate in vel_modes:
            if rate == 0:
                total += piece * dt_expr
                continue
            if (rate < 0) is not sp.true or c2_pos is not sp.true:
                return None
            omega = sp.sqrt(-c2 * rate)
            if self.guards:
                omega = sp.refine(omega, sp.And(*self.guards))
            omega = sp.simplify(omega)
            total += piece * sp.sin(omega * dt_expr) / omega
        return sp.simplify(total)

    def _solve_laplace(self, x, y, dx_dom, dy_dom, left, right, bot, top):
        x0, x1 = dx_dom.lo, dx_dom.hi
        y0, y1 = dy_dom.lo, dy_dom.hi
        u00 = left.subs(y, y0)
        u01 = left.subs(y, y1)
        u10 = right.subs(y, y0)
        u11 = right.subs(y, y1)
        corners = (
            sp.simplify(u00 - bot.subs(x, x0)),
            sp.simplify(u10 - bot.subs(x, x1)),
            sp.simplify(u01 - top.subs(x, x0)),
            sp.simplify(u11 - top.subs(x, x1)),
        )
        if any(c != 0 for c in corners):
            return None
        lx, ly = x1 - x0, y1 - y0
        sx, sy = (x - x0) / lx, (y - y0) / ly
        lift = sp.simplify(
            (1 - sx) * (1 - sy) * u00 + sx * (1 - sy) * u10 + (1 - sx) * sy * u01 + sx * sy * u11
        )
        rem_bot = sp.simplify(bot - lift.subs(y, y0))
        rem_top = sp.simplify(top - lift.subs(y, y1))
        rem_left = sp.simplify(left - lift.subs(x, x0))
        rem_right = sp.simplify(right - lift.subs(x, x1))
        total = lift
        for rem, var, a, b, other, oa, ob, flip in (
            (rem_bot, x, x0, x1, y, y0, y1, True),
            (rem_top, x, x0, x1, y, y0, y1, False),
            (rem_left, y, y0, y1, x, x0, x1, True),
            (rem_right, y, y0, y1, x, x0, x1, False),
        ):
            modes = _eigenmodes(rem, var, a, b, "dirichlet", "dirichlet")
            if modes is None:
                return None
            span = ob - oa
            for piece, rate in modes:
                if (rate < 0) is not sp.true:
                    return None
                lam = sp.simplify(sp.sqrt(-rate))
                arg = ob - other if flip else other - oa
                total += piece * sp.sinh(lam * arg) / sp.sinh(lam * span)
        return sp.simplify(total)

    def _grid_solution(
        self, engine, space, time, x_exact, x_grid, t_exact, t_grid, rows, trace, at
    ):
        nx = len(x_grid) - 1
        x_lo = x_grid[0]
        dx = (x_grid[-1] - x_lo) / nx
        digits = trace["precision"]
        trace["lastStep"] = scalar(t_exact[-1] - t_exact[-2])

        def at_point(arg_x, arg_t):
            self.check_domain((arg_x, arg_t), at)
            qx, qt = term(arg_x, at), term(arg_t, at)
            if qx.free_symbols or qt.free_symbols:
                raise FormaError(at, "E_ARG", "Supply numerical coordinates.")
            xf, tf = float(qx.evalf()), float(qt.evalf())
            xi = next((i for i, v in enumerate(x_exact) if v == qx), None)
            ti = next((j for j, v in enumerate(t_exact) if v == qt), None)
            if xi is not None and ti is not None:
                return scalar(
                    sp.Float(rows[ti][xi], digits),
                    arg_x,
                    arg_t,
                    guards=self.guards,
                    trace={**trace, "sample": "node"},
                )
            i0 = max(0, min(nx - 1, int((xf - x_lo) / dx)))
            while i0 + 1 < nx and x_grid[i0 + 1] < xf:
                i0 += 1
            while i0 > 0 and x_grid[i0] > xf:
                i0 -= 1
            j0 = 0
            while j0 + 1 < len(t_grid) - 1 and t_grid[j0 + 1] <= tf:
                j0 += 1
            tx = (
                0.0
                if x_grid[i0 + 1] == x_grid[i0]
                else (xf - x_grid[i0]) / (x_grid[i0 + 1] - x_grid[i0])
            )
            tt = (
                0.0
                if t_grid[j0 + 1] == t_grid[j0]
                else (tf - t_grid[j0]) / (t_grid[j0 + 1] - t_grid[j0])
            )
            v00, v10 = rows[j0][i0], rows[j0][i0 + 1]
            v01, v11 = rows[j0 + 1][i0], rows[j0 + 1][i0 + 1]
            val = (
                (1.0 - tx) * (1.0 - tt) * v00
                + tx * (1.0 - tt) * v10
                + (1.0 - tx) * tt * v01
                + tx * tt * v11
            )
            return scalar(
                sp.Float(val, digits),
                arg_x,
                arg_t,
                guards=self.guards,
                trace={**trace, "sample": "interpolated"},
            )

        return {
            "solution": Native(at_point),
            "trace": trace,
            "termination": "completed",
            "status": "solved",
        }

    def crank_nicolson(self, engine, diffusivity, x, t, bc0, bc1, profile, options, at, reason):
        space, time = [d for _, d in self.domains]
        if space.lo == space.hi or time.lo == time.hi:
            return unsupported("PDE numerical mesh requires nondegenerate space and time intervals")
        dt_opt = term(options.get("step", scalar((time.hi - time.lo) / 100)), at)
        if dt_opt.free_symbols or dt_opt.is_positive is not True or dt_opt.is_finite is not True:
            raise FormaError(at, "E_ARG", "PDE time step must be positive.")
        if _coefficient_bounds(diffusivity, self.domains) is None:
            return unsupported("could not establish finite nonnegative diffusivity over the domain")
        k0, g0 = bc0
        k1, g1 = bc1
        nx = 64
        mesh = _pde_mesh(space, time, nx)
        if mesh is None:
            return unsupported("mesh exceeds binary64 resolution")
        x_exact, x_grid, dx, t_lo, _ = mesh
        x_lo, x_hi = x_grid[0], x_grid[-1]

        f_init = sp.lambdify(x, profile, "math", dummify=True)
        f_dinit = sp.lambdify(x, profile.diff(x), "math", dummify=True)
        f_g0 = sp.lambdify(t, g0, "math", dummify=True)
        f_g1 = sp.lambdify(t, g1, "math", dummify=True)
        f_diff = sp.lambdify((x, t), diffusivity, "math", dummify=True)

        try:
            u = [float(f_init(xi)) for xi in x_grid]
            b0_curr = float(f_g0(t_lo))
            b1_curr = float(f_g1(t_lo))
            c0_lhs = u[0] if k0 == "dirichlet" else float(f_dinit(x_lo))
            c1_lhs = u[-1] if k1 == "dirichlet" else float(f_dinit(x_hi))
        except (ValueError, TypeError, ArithmeticError):
            return unsupported("nonfinite initial or boundary data")
        if not (
            all(math.isfinite(v) for v in u)
            and math.isfinite(b0_curr)
            and math.isfinite(b1_curr)
            and math.isfinite(c0_lhs)
            and math.isfinite(c1_lhs)
        ):
            return unsupported("nonfinite initial or boundary data")
        if abs(c0_lhs - b0_curr) > 1e-9 or abs(c1_lhs - b1_curr) > 1e-9:
            return unsupported("initial and boundary conditions are incompatible at a corner")
        if k0 == "dirichlet":
            u[0] = b0_curr
        if k1 == "dirichlet":
            u[-1] = b1_curr

        t_exact = [time.lo]
        t_grid = [t_lo]
        rows = [list(u)]
        cur_t = time.lo
        n_nodes = nx + 1
        while cur_t < time.hi:
            engine.tick(at)
            next_t = min(cur_t + dt_opt, time.hi)
            t0_f = float(cur_t.evalf())
            t1_f = float(next_t.evalf())
            ht = t1_f - t0_f
            if not math.isfinite(ht) or ht <= 0:
                return unsupported("time step exceeds binary64 resolution")
            t_mid = t0_f + 0.5 * ht
            try:
                b0_next = float(f_g0(t1_f))
                b1_next = float(f_g1(t1_f))
                rs = []
                for i in range(n_nodes):
                    d_val = float(f_diff(x_grid[i], t_mid))
                    if not math.isfinite(d_val) or d_val < 0.0:
                        return unsupported(
                            "diffusivity must be finite and nonnegative on the domain"
                        )
                    rs.append(0.5 * d_val * ht / (dx * dx))
            except (ValueError, TypeError, ArithmeticError):
                return unsupported("nonfinite PDE coefficient or boundary")
            if not (math.isfinite(b0_next) and math.isfinite(b1_next)):
                return unsupported("nonfinite boundary value")

            lower = [0.0] * n_nodes
            diag = [0.0] * n_nodes
            upper = [0.0] * n_nodes
            rhs = [0.0] * n_nodes

            if k0 == "dirichlet":
                diag[0] = 1.0
                rhs[0] = b0_next
            else:
                r0 = rs[0]
                diag[0] = 1.0 + 2.0 * r0
                upper[0] = -2.0 * r0
                rhs[0] = (
                    (1.0 - 2.0 * r0) * u[0] + 2.0 * r0 * u[1] - 2.0 * r0 * dx * (b0_curr + b0_next)
                )

            for i in range(1, nx):
                ri = rs[i]
                lower[i] = -ri
                diag[i] = 1.0 + 2.0 * ri
                upper[i] = -ri
                rhs[i] = ri * u[i - 1] + (1.0 - 2.0 * ri) * u[i] + ri * u[i + 1]

            if k1 == "dirichlet":
                diag[nx] = 1.0
                rhs[nx] = b1_next
            else:
                rn = rs[nx]
                lower[nx] = -2.0 * rn
                diag[nx] = 1.0 + 2.0 * rn
                rhs[nx] = (
                    (1.0 - 2.0 * rn) * u[nx]
                    + 2.0 * rn * u[nx - 1]
                    + 2.0 * rn * dx * (b1_curr + b1_next)
                )

            u_next = _thomas_solve(lower, diag, upper, rhs)
            if u_next is None or not all(math.isfinite(v) for v in u_next):
                return unsupported("nonfinite Crank-Nicolson iterate")
            u = u_next
            b0_curr, b1_curr = b0_next, b1_next
            cur_t = next_t
            t_exact.append(cur_t)
            t_grid.append(t1_f)
            rows.append(u)

        digits = min(engine.digits, 16)
        trace = {
            "kind": "approximate",
            "method": "crank_nicolson",
            "backend": "forma",
            "reason": reason,
            "precision": digits,
            "requestedPrecision": engine.digits,
            "arithmetic": "binary64",
            "domain": (space, time),
            "boundaries": (k0, k1),
            "nx": nx,
            "nt": len(t_grid) - 1,
            "dx": scalar((space.hi - space.lo) / nx),
            "dt": scalar(dt_opt),
            "nodes": (nx + 1) * len(t_grid),
            "interpolant": "bilinear",
            "error": None,
        }
        return self._grid_solution(
            engine, space, time, x_exact, x_grid, t_exact, t_grid, rows, trace, at
        )

    def leapfrog(self, engine, c2, x, t, bc0, bc1, profile, vel, options, at, reason):
        space, time = [d for _, d in self.domains]
        if space.lo == space.hi or time.lo == time.hi:
            return unsupported("PDE numerical mesh requires nondegenerate space and time intervals")
        k0, g0 = bc0
        k1, g1 = bc1
        nx = 64
        mesh = _pde_mesh(space, time, nx)
        if mesh is None:
            return unsupported("mesh exceeds binary64 resolution")
        x_exact, x_grid, dx, t_lo, t_hi = mesh
        x_lo, x_hi = x_grid[0], x_grid[-1]

        speed_squared = _coefficient_bounds(c2, self.domains)
        if speed_squared is None:
            return unsupported(
                "could not establish finite nonnegative squared speed over the domain"
            )

        f_init = sp.lambdify(x, profile, "math", dummify=True)
        f_dinit = sp.lambdify(x, profile.diff(x), "math", dummify=True)
        f_vel = sp.lambdify(x, vel, "math", dummify=True)
        f_g0 = sp.lambdify(t, g0, "math", dummify=True)
        f_g1 = sp.lambdify(t, g1, "math", dummify=True)
        f_c2 = sp.lambdify((x, t), c2, "math", dummify=True)

        try:
            u0 = [float(f_init(xi)) for xi in x_grid]
            v0 = [float(f_vel(xi)) for xi in x_grid]
            b0_0 = float(f_g0(t_lo))
            b1_0 = float(f_g1(t_lo))
            c0_lhs = u0[0] if k0 == "dirichlet" else float(f_dinit(x_lo))
            c1_lhs = u0[-1] if k1 == "dirichlet" else float(f_dinit(x_hi))
        except (ValueError, TypeError, ArithmeticError):
            return unsupported("nonfinite wave initial, boundary or speed data")
        if not (
            all(math.isfinite(v) for v in (*u0, *v0))
            and math.isfinite(b0_0)
            and math.isfinite(b1_0)
            and math.isfinite(c0_lhs)
            and math.isfinite(c1_lhs)
        ):
            return unsupported("nonfinite wave initial, boundary or speed data")
        if abs(c0_lhs - b0_0) > 1e-9 or abs(c1_lhs - b1_0) > 1e-9:
            return unsupported("initial and boundary conditions are incompatible at a corner")
        if k0 == "dirichlet":
            u0[0] = b0_0
        if k1 == "dirichlet":
            u0[-1] = b1_0

        c_max = math.sqrt(float(speed_squared.hi))
        if "step" in options:
            dt_opt = term(options["step"], at)
            if (
                dt_opt.free_symbols
                or dt_opt.is_positive is not True
                or dt_opt.is_finite is not True
            ):
                raise FormaError(at, "E_ARG", "PDE time step must be positive.")
        else:
            required = 2.0 * c_max * (t_hi - t_lo) / dx
            if required > engine.remaining:
                raise FormaError(at, "E_LIMIT", "Wave mesh exceeds the evaluation step limit.")
            min_steps = max(100, math.ceil(required))
            dt_opt = (time.hi - time.lo) / sp.Integer(min_steps)

        def laplacian(arr, q0_val, q1_val):
            inv_dx2 = 1.0 / (dx * dx)
            out = [0.0] * (nx + 1)
            if k0 == "neumann":
                out[0] = (2.0 * (arr[1] - arr[0]) - 2.0 * dx * q0_val) * inv_dx2
            for i in range(1, nx):
                out[i] = (arr[i - 1] - 2.0 * arr[i] + arr[i + 1]) * inv_dx2
            if k1 == "neumann":
                out[nx] = (2.0 * (arr[nx - 1] - arr[nx]) + 2.0 * dx * q1_val) * inv_dx2
            return out

        t_exact = [time.lo]
        t_grid = [t_lo]
        rows = [list(u0)]
        cur_t = time.lo
        u_prev = None
        u_curr = list(u0)
        prev_ht = None
        max_cfl = 0.0

        while cur_t < time.hi:
            engine.tick(at)
            next_t = min(cur_t + dt_opt, time.hi)
            t0_f = float(cur_t.evalf())
            t1_f = float(next_t.evalf())
            ht = t1_f - t0_f
            if not math.isfinite(ht) or ht <= 0:
                return unsupported("time step exceeds binary64 resolution")
            try:
                b0_curr = float(f_g0(t0_f))
                b1_curr = float(f_g1(t0_f))
                b0_next = float(f_g0(t1_f))
                b1_next = float(f_g1(t1_f))
                c2_row = [float(f_c2(xi, t0_f)) for xi in x_grid]
            except (ValueError, TypeError, ArithmeticError):
                return unsupported("nonfinite wave coefficient or boundary")
            if not (
                all(math.isfinite(v) for v in c2_row)
                and all(math.isfinite(v) for v in (b0_curr, b1_curr, b0_next, b1_next))
            ):
                return unsupported("nonfinite wave coefficient or boundary")
            if any(v < 0.0 for v in c2_row):
                return unsupported("wave speed squared must be nonnegative on the domain")
            step_cfl = max(c_max, math.sqrt(max(c2_row))) * ht / dx
            if step_cfl > 1.0 + 1e-12:
                return unsupported(
                    "wave leapfrog step violates CFL stability condition (c*dt <= dx)"
                )
            max_cfl = max(max_cfl, step_cfl)
            lap = laplacian(u_curr, b0_curr, b1_curr)
            if u_prev is None:
                # Second-order Taylor startup step.
                u_next = [
                    u_curr[i] + ht * v0[i] + 0.5 * ht * ht * c2_row[i] * lap[i]
                    for i in range(nx + 1)
                ]
            else:
                ratio = ht / prev_ht
                coeff = 0.5 * ht * (prev_ht + ht)
                u_next = [
                    u_curr[i] + ratio * (u_curr[i] - u_prev[i]) + coeff * c2_row[i] * lap[i]
                    for i in range(nx + 1)
                ]
            if k0 == "dirichlet":
                u_next[0] = b0_next
            if k1 == "dirichlet":
                u_next[nx] = b1_next
            if not all(math.isfinite(v) for v in u_next):
                return unsupported("nonfinite leapfrog iterate")
            u_prev = u_curr
            u_curr = u_next
            prev_ht = ht
            cur_t = next_t
            t_exact.append(cur_t)
            t_grid.append(t1_f)
            rows.append(u_curr)

        digits = min(engine.digits, 16)
        trace = {
            "kind": "approximate",
            "method": "leapfrog",
            "backend": "forma",
            "reason": reason,
            "precision": digits,
            "requestedPrecision": engine.digits,
            "arithmetic": "binary64",
            "domain": (space, time),
            "boundaries": (k0, k1),
            "nx": nx,
            "nt": len(t_grid) - 1,
            "dx": scalar((space.hi - space.lo) / nx),
            "dt": scalar(dt_opt),
            "cfl": max_cfl,
            "nodes": (nx + 1) * len(t_grid),
            "interpolant": "bilinear",
            "error": None,
        }
        return self._grid_solution(
            engine, space, time, x_exact, x_grid, t_exact, t_grid, rows, trace, at
        )

    def _solve_system(self, engine, options, at, method):
        if self.kind != "ode" or len(self.domains) != 1:
            return unsupported("coupled systems are supported for 1D ODEs only")
        unknowns = self.applied
        m = len(unknowns)
        if not isinstance(self.equation, tuple) or len(self.equation) != m:
            return unsupported("supply one equation per unknown function in an ODE system")
        if any(e.guards for e in self.equation) or any(c.guards for c in self.data):
            return unsupported("ODE system requires total equations and conditions")
        x = self.domains[0][0].term
        domain = self.domains[0][1]
        eqs = [residual(e, at) for e in self.equation]
        conditions = [residual(c, at) for c in self.data]
        funcs = {u.func for u in unknowns}
        if any(eq.atoms(AppliedUndef) - set(unknowns) for eq in eqs) or any(
            f.func not in funcs for c in conditions for f in c.atoms(AppliedUndef)
        ):
            return unsupported("ODE system contains unrecognized unknown functions")
        endpoints = (domain.lo, domain.hi)
        params = set().union(*(e.free_symbols for e in [*eqs, *conditions, *endpoints])) - {x}
        if params and (method != "auto" or engine.mode == "numeric"):
            return unsupported("numerical solution needs concrete parameters")

        # Require explicit first-order system M * y' = r with invertible M.
        ders = [u.diff(x) for u in unknowns]
        der_set = set(ders)
        for eq in eqs:
            for d in eq.atoms(sp.Derivative):
                if d not in der_set:
                    from .ode_systems import solve_higher_order_system

                    return solve_higher_order_system(
                        self, engine, eqs, conditions, unknowns, x, params, options, at, method
                    )
        M = sp.Matrix([[eq.diff(d) for d in ders] for eq in eqs])
        if any(entry.has(sp.Derivative) for entry in M):
            return unsupported("ODE system must be linear in the first derivatives")
        det = sp.simplify(M.det())
        if det.is_zero is not False:
            # Do not cancel a factor that vanishes inside the integration interval.
            if det.has(AppliedUndef) or det.free_symbols - {x}:
                return unsupported("cannot establish an invertible derivative matrix")
            try:
                zeros = sp.solveset(det, x, domain=sp.Interval(domain.lo, domain.hi))
            except (NotImplementedError, ValueError, BasePolynomialError):
                return unsupported("cannot establish an invertible derivative matrix")
            if zeros is not sp.EmptySet:
                return unsupported("singular derivative matrix on the requested interval")
        zeros = dict.fromkeys(ders, sp.S.Zero)
        neg_rest = sp.Matrix([-eq.xreplace(zeros) for eq in eqs])
        try:
            rhs = [sp.simplify(val) for val in M.LUsolve(neg_rest)]
        except ValueError:
            return unsupported("ODE system derivatives are not explicitly solvable")
        if any(r.has(sp.Derivative, sp.Subs) for r in rhs):
            return unsupported("ODE system derivatives are not explicitly solvable")

        # Parse one explicit initial/boundary condition per unknown inside [lo, hi].
        if len(conditions) != m:
            return unsupported(f"supply {m} conditions for an ODE system of size {m}")
        ic_by_func = {}
        for c in conditions:
            if c.has(sp.Derivative, sp.Subs):
                return unsupported("ODE system conditions must specify unknown values directly")
            calls = [
                call
                for call in c.atoms(AppliedUndef)
                if call.func in funcs and len(call.args) == 1 and not call.args[0].has(x)
            ]
            if len(calls) != 1:
                return unsupported("each condition must constrain one unknown at a point")
            atom = calls[0]
            point = atom.args[0]
            if (point >= domain.lo) is not sp.true or (point <= domain.hi) is not sp.true:
                return unsupported("condition point is outside the interval")
            coeff = c.coeff(atom)
            if coeff.is_zero is not False or coeff.has(x) or coeff.has(AppliedUndef):
                return unsupported("condition must be linear in the unknown value")
            val = sp.simplify(-(c - coeff * atom) / coeff)
            if (
                val.has(x)
                or any(val.has(fn) for fn in funcs)
                or sp.simplify(c - coeff * (atom - val)) != 0
            ):
                return unsupported("initial condition value is not fixed")
            if atom.func in ic_by_func:
                return unsupported("supply one condition per unknown function")
            ic_by_func[atom.func] = (point, val)

        if method in _ODE_NUMERICAL:
            if any(sp.simplify(ic_by_func[u.func][0] - domain.lo) != 0 for u in unknowns):
                return unsupported(
                    f"{method} requires all initial conditions at the start of the interval"
                )
            init_vals = [ic_by_func[u.func][1] for u in unknowns]
            return self._integrate_system(
                engine, rhs, x, unknowns, init_vals, options, at, method
            )

        try:
            # Evaluate integrals before applying initial values. In particular,
            # a constant forcing term integrates to a linear function of time.
            families = dsolve_system(
                [sp.Eq(d, r) for d, r in zip(ders, rhs)], list(unknowns), x, doit=True
            )
            if len(families) != 1:
                return unsupported("no unique explicit solution for ODE system")
            by_lhs = {eq.lhs: eq.rhs for eq in families[0] if isinstance(eq, sp.Equality)}
            if set(by_lhs) != set(unknowns):
                return unsupported("no explicit symbolic solution for ODE system")
            general = [by_lhs[u] for u in unknowns]
            constants = set().union(*(r.free_symbols for r in general)) - {x} - params
            constraints = []
            for u, res in zip(unknowns, general):
                time, value = ic_by_func[u.func]
                constraints.append(res.subs(x, time) - value)
            bindings = sp.solve(constraints, sorted(constants, key=sp.default_sort_key), dict=True)
            if len(bindings) != 1 or bindings[0].keys() != constants:
                return unsupported("conditions do not determine a unique system solution")
            results = [sp.simplify(r.subs(bindings[0])) for r in general]
        except (NotImplementedError, ValueError, TypeError, BasePolynomialError):
            return unsupported("no explicit symbolic solution for ODE system")
        if any(
            r.has(sp.Integral, AppliedUndef) or (r.free_symbols - {x} - params) for r in results
        ):
            return unsupported("no closed solution for ODE system")

        # Independent substitution check against every original equation and condition.
        func_map = {u.func: res for u, res in zip(unknowns, results)}

        def substitute(expr):
            replaced = expr.replace(
                lambda node: node.func in func_map,
                lambda node: func_map[node.func].subs({x: node.args[0]}, simultaneous=True),
            )
            return sp.simplify(replaced.doit())

        if any(substitute(e) != 0 for e in [*eqs, *conditions]):
            return unsupported("candidate failed ODE system residual or condition checks")
        interval = sp.Interval(domain.lo, domain.hi)
        for res in results:
            try:
                if (
                    interval.is_subset(sp.calculus.util.continuous_domain(res, x, sp.S.Reals))
                    is not True
                ):
                    return unsupported("candidate does not cover the domain")
            except NotImplementedError:
                return unsupported("could not establish the solution domain")

        def make_component(res):
            def comp(arg):
                guards = self.check_domain((arg,), at)
                expr = res.subs({x: arg.term}, simultaneous=True)
                return scalar(expr, arg, guards=(*guards, *self.guards), at=at)

            return Native(comp)

        def eval_all(arg):
            guards = self.check_domain((arg,), at)
            return tuple(
                scalar(
                    res.subs({x: arg.term}, simultaneous=True),
                    arg,
                    guards=(*guards, *self.guards),
                    at=at,
                )
                for res in results
            )

        named = {label: make_component(res) for label, res in zip(self.names, results)}
        return {
            "termination": "completed",
            "status": "solved",
            "solution": Native(eval_all),
            "solutions": named,
            "expression": tuple(scalar(res, guards=self.guards) for res in results),
            "residual": tuple(scalar(0) for _ in range(m)),
            "trace": {
                "method": "dsolve_system",
                "backend": "sympy",
                "sympy": sp.__version__,
                "domain": domain,
                "kind": "symbolic" if params else "exact",
                "systemSize": m,
                "conditionsChecked": len(conditions),
            },
        }

    def _integrate_system(self, engine, rhs, x, unknowns, init_vals, options, at, method):
        if method == "rk4":
            return self._rk4_system(engine, rhs, x, unknowns, init_vals, options, at)
        if method == "rk45":
            return self._rk45_system(engine, rhs, x, unknowns, init_vals, options, at)
        return self._trapezoidal_system(engine, rhs, x, unknowns, init_vals, options, at)

    def _compile_ode_rhs(self, rhs, x, unknowns):
        m = len(unknowns)
        state_syms = [sp.Dummy(f"s{k}", real=True) for k in range(m)]
        sub_map = dict(zip(unknowns, state_syms))
        exprs = [r.xreplace(sub_map) for r in rhs]
        if any(r.has(AppliedUndef, sp.Derivative, sp.Subs) for r in exprs):
            return None, None, None
        compiled = sp.lambdify((x, *state_syms), exprs, "mpmath", dummify=True)
        return state_syms, exprs, compiled

    def _hermite_solution(
        self, domain, node_t_mp, exact_index, node_vals, mp_vals, mp_derivs, digits, trace, vector, at
    ):
        def sample_at(arg):
            self.check_domain((arg,), at)
            q = term(arg, at)
            if q.free_symbols:
                raise FormaError(at, "E_ARG", "Supply a numerical time.")
            if q in exact_index:
                idx = exact_index[q]
                return tuple(
                    scalar(v, arg, guards=self.guards, trace={**trace, "sample": "node"})
                    for v in node_vals[idx]
                )
            with mp.workdps(digits + 8):
                q_mp = mp.mpf(str(q.evalf(digits + 8)))
                idx = bisect_left(node_t_mp, q_mp)
                if idx < len(node_t_mp) and node_t_mp[idx] == q_mp:
                    return tuple(
                        scalar(v, arg, guards=self.guards, trace={**trace, "sample": "node"})
                        for v in node_vals[idx]
                    )
                idx = max(1, min(idx, len(node_t_mp) - 1))
                ta, tb = node_t_mp[idx - 1], node_t_mp[idx]
                if q_mp == ta:
                    return tuple(
                        scalar(v, arg, guards=self.guards, trace={**trace, "sample": "node"})
                        for v in node_vals[idx - 1]
                    )
                if q_mp == tb:
                    return tuple(
                        scalar(v, arg, guards=self.guards, trace={**trace, "sample": "node"})
                        for v in node_vals[idx]
                    )
                h = tb - ta
                s = (q_mp - ta) / h
                s2 = s * s
                s3 = s2 * s
                h00 = 2 * s3 - 3 * s2 + 1
                h10 = s3 - 2 * s2 + s
                h01 = -2 * s3 + 3 * s2
                h11 = s3 - s2
                ya, fa = mp_vals[idx - 1], mp_derivs[idx - 1]
                yb, fb = mp_vals[idx], mp_derivs[idx]
                vals = tuple(
                    sp.Float(str(h00 * a + h10 * h * da + h01 * b + h11 * h * db), digits)
                    for a, da, b, db in zip(ya, fa, yb, fb)
                )
            return tuple(
                scalar(v, arg, guards=self.guards, trace={**trace, "sample": "interpolated"})
                for v in vals
            )

        def make_comp(idx):
            return Native(lambda arg: sample_at(arg)[idx])

        report = {
            "solution": Native(sample_at) if vector else make_comp(0),
            "trace": trace,
            "termination": "completed",
            "status": "solved",
        }
        if vector:
            report["solutions"] = {label: make_comp(i) for i, label in enumerate(self.names)}
        return report

    def _rk4_system(self, engine, rhs, x, unknowns, init_vals, options, at):
        domain = self.domains[0][1]
        m = len(unknowns)
        vector = isinstance(self.applied, tuple)
        step_limit = _parse_step_limit(options, None, at)
        default_step = (domain.hi - domain.lo) / 100 if domain.hi > domain.lo else sp.S.One
        step = term(options.get("step", scalar(default_step)), at)
        if step.free_symbols or step.is_positive is not True or step.is_finite is not True:
            raise FormaError(at, "E_ARG", "RK4 step must be positive.")
        _, _, compiled = self._compile_ode_rhs(rhs, x, unknowns)
        if compiled is None:
            return unsupported("RK4 needs an explicit first-order system")
        digits = engine.digits

        def deriv(z, state):
            out = [mp.mpf(v) for v in compiled(z, *state)]
            if not all(mp.isfinite(s) for s in out):
                raise ArithmeticError("nonfinite derivative")
            return out

        def snapshot(state):
            values = state if vector else state[:1]
            return tuple(sp.Float(str(s), digits) for s in values)

        taken = 0
        with mp.workdps(digits + 8):

            def mpnum(val):
                return mp.mpf(str(val.evalf(digits + 8)))

            t = domain.lo
            state = [mpnum(v) for v in init_vals]
            if not all(mp.isfinite(s) for s in state):
                return unsupported("nonfinite RK4 initial state")
            nodes = {t: snapshot(state)}
            while t < domain.hi:
                if step_limit is not None and taken >= step_limit:
                    return _limit_report(
                        "ODE step limit reached",
                        {
                            "kind": "approximate",
                            "method": "rk4",
                            "backend": "forma",
                            "domain": domain,
                            "step": scalar(step),
                            "stepLimit": step_limit,
                            "steps": taken,
                        },
                    )
                engine.tick(at)
                end = min(t + step, domain.hi)
                if end == t:
                    return unsupported("RK4 step is too small to advance time")
                h, z = mpnum(end - t), mpnum(t)
                try:
                    k1 = deriv(z, state)
                    k2 = deriv(z + h / 2, [y + h * a / 2 for y, a in zip(state, k1)])
                    k3 = deriv(z + h / 2, [y + h * a / 2 for y, a in zip(state, k2)])
                    k4 = deriv(z + h, [y + h * a for y, a in zip(state, k3)])
                except (ZeroDivisionError, ValueError, TypeError, ArithmeticError):
                    return unsupported("nonfinite RK4 iterate")
                state = [
                    y + h * (a + 2 * b + 2 * c + d) / 6
                    for y, a, b, c, d in zip(state, k1, k2, k3, k4)
                ]
                if not all(mp.isfinite(s) for s in state):
                    return unsupported("nonfinite RK4 iterate")
                t = end
                taken += 1
                nodes[t] = snapshot(state)

        trace = {
            "kind": "approximate",
            "method": "rk4",
            "backend": "forma",
            "mpmath": mp.__version__,
            "domain": domain,
            "precision": digits,
            "step": scalar(step),
            "nodes": len(nodes),
            "interpolant": "linear",
            "error": None,
        }
        if step_limit is not None:
            trace["stepLimit"] = step_limit

        if vector:
            trace["systemSize"] = m
        elif m > 1:
            trace["order"] = m

        def sample_at(arg):
            self.check_domain((arg,), at)
            q = term(arg, at)
            if q.free_symbols:
                raise FormaError(at, "E_ARG", "Supply a numerical time.")
            if q in nodes:
                return tuple(
                    scalar(v, arg, guards=self.guards, trace={**trace, "sample": "node"})
                    for v in nodes[q]
                )
            a = max(z for z in nodes if z <= q)
            b = min(z for z in nodes if z >= q)
            if a == b:
                vals = nodes[a]
            else:
                vals = tuple(
                    va + (q - a) * (vb - va) / (b - a) for va, vb in zip(nodes[a], nodes[b])
                )
            return tuple(
                scalar(v, arg, guards=self.guards, trace={**trace, "sample": "interpolated"})
                for v in vals
            )

        def make_comp(idx):
            return Native(lambda arg: sample_at(arg)[idx])

        report = {
            "solution": Native(sample_at) if vector else make_comp(0),
            "trace": trace,
            "termination": "completed",
            "status": "solved",
        }
        if vector:
            report["solutions"] = {label: make_comp(i) for i, label in enumerate(self.names)}
        return report

    def _rk45_system(self, engine, rhs, x, unknowns, init_vals, options, at):
        """Adaptive Dormand-Prince 5(4) stepper with cubic Hermite dense output."""
        domain = self.domains[0][1]
        m = len(unknowns)
        vector = isinstance(self.applied, tuple)
        atol_sym, rtol_sym = _parse_ode_tolerances(options, at)
        step_limit = _parse_step_limit(options, 10000, at)
        init_step_sym = None
        if "step" in options:
            init_step_sym = term(options["step"], at)
            if (
                init_step_sym.free_symbols
                or init_step_sym.is_positive is not True
                or init_step_sym.is_finite is not True
            ):
                raise FormaError(at, "E_ARG", "RK45 initial step must be positive.")
        _, _, compiled = self._compile_ode_rhs(rhs, x, unknowns)
        if compiled is None:
            return unsupported("rk45 needs an explicit first-order system")
        digits = engine.digits

        def deriv(z, state):
            out = [mp.mpf(v) for v in compiled(z, *state)]
            if not all(mp.isfinite(s) for s in out):
                raise ArithmeticError("nonfinite derivative")
            return out

        def snapshot(state):
            values = state if vector else state[:1]
            return tuple(sp.Float(str(s), digits) for s in values)

        def kept(vec):
            return tuple(vec if vector else vec[:1])

        accepted = 0
        rejected = 0
        min_h = None
        max_h = None
        last_h = None
        max_err_ratio = mp.mpf(0)

        with mp.workdps(digits + 8):

            def mpnum(val):
                return mp.mpf(str(val.evalf(digits + 8)))

            c_mp = [_mp_frac(q) for q in _DP_C]
            a_mp = [tuple(_mp_frac(q) for q in row) for row in _DP_A]
            e_mp = [_mp_frac(q) for q in _DP_E]
            atol = mpnum(atol_sym)
            rtol = mpnum(rtol_sym)
            t = mpnum(domain.lo)
            t_end = mpnum(domain.hi)
            span = t_end - t
            state = [mpnum(v) for v in init_vals]
            if not all(mp.isfinite(s) for s in state):
                return unsupported("nonfinite RK45 initial state")
            try:
                k1 = deriv(t, state)
            except (ZeroDivisionError, ValueError, TypeError, ArithmeticError):
                return unsupported("nonfinite RK45 initial derivative")

            node_t_mp = [t]
            exact_index = {domain.lo: 0}
            node_vals = [snapshot(state)]
            mp_vals = [kept(state)]
            mp_derivs = [kept(k1)]

            if span > 0:
                if init_step_sym is not None:
                    h = min(mpnum(init_step_sym), span)
                else:
                    # Standard Hairer-Norsett-Wanner initial step size heuristic.
                    d0 = mp.sqrt(
                        sum((y / (atol + rtol * abs(y))) ** 2 for y in state) / m
                    )
                    d1 = mp.sqrt(
                        sum((f / (atol + rtol * abs(y))) ** 2 for y, f in zip(state, k1)) / m
                    )
                    if d0 < mp.mpf("1e-5") or d1 < mp.mpf("1e-5"):
                        h = min(span / 100, mp.mpf("1e-4"))
                    else:
                        h = min(span / 10, mp.mpf("0.01") * d0 / d1)
                    if h <= 0:
                        h = span / 100

                attempts = 0
                while t < t_end:
                    if accepted >= step_limit or attempts >= 4 * step_limit:
                        return _limit_report(
                            "ODE step limit reached",
                            {
                                "kind": "approximate",
                                "method": "rk45",
                                "backend": "forma",
                                "domain": domain,
                                "atol": scalar(atol_sym),
                                "rtol": scalar(rtol_sym),
                                "stepLimit": step_limit,
                                "acceptedSteps": accepted,
                                "rejectedSteps": rejected,
                            },
                        )
                    engine.tick(at)
                    attempts += 1
                    hit_end = t + h >= t_end
                    h_step = t_end - t if hit_end else h
                    t_next = t_end if hit_end else t + h_step
                    if t_next <= t:
                        return unsupported("RK45 step is too small to advance time")
                    try:
                        ks = [k1]
                        for stage in range(1, 7):
                            row = a_mp[stage]
                            y_s = [
                                state[j] + h_step * sum(row[r] * ks[r][j] for r in range(stage))
                                for j in range(m)
                            ]
                            if not all(mp.isfinite(v) for v in y_s):
                                raise ArithmeticError("nonfinite stage")
                            t_s = t_next if stage >= 5 else t + c_mp[stage] * h_step
                            if stage == 6:
                                y_next = y_s
                                k7 = deriv(t_next, y_next)
                                ks.append(k7)
                            else:
                                ks.append(deriv(t_s, y_s))
                    except (ZeroDivisionError, ValueError, TypeError, ArithmeticError):
                        rejected += 1
                        h = h_step * mp.mpf("0.25")
                        if t + h <= t:
                            return unsupported("nonfinite RK45 iterate")
                        continue

                    err_sq = mp.mpf(0)
                    for j in range(m):
                        err_j = h_step * sum(e_mp[r] * ks[r][j] for r in range(7))
                        scale_j = atol + rtol * max(abs(state[j]), abs(y_next[j]))
                        ratio = err_j / scale_j
                        err_sq += ratio * ratio
                    err_norm = mp.sqrt(err_sq / m)
                    if not mp.isfinite(err_norm):
                        return unsupported("nonfinite RK45 error estimate")

                    if err_norm <= 1:
                        accepted += 1
                        t = t_next
                        state = y_next
                        k1 = ks[6]
                        min_h = h_step if min_h is None else min(min_h, h_step)
                        max_h = h_step if max_h is None else max(max_h, h_step)
                        last_h = h_step
                        max_err_ratio = max(max_err_ratio, err_norm)
                        idx = len(node_t_mp)
                        node_t_mp.append(t)
                        if hit_end:
                            exact_index[domain.hi] = idx
                        node_vals.append(snapshot(state))
                        mp_vals.append(kept(state))
                        mp_derivs.append(kept(k1))
                        if err_norm == 0:
                            factor = mp.mpf(5)
                        else:
                            factor = min(
                                mp.mpf(5),
                                max(mp.mpf("0.2"), mp.mpf("0.9") * (err_norm ** mp.mpf("-0.2"))),
                            )
                        h = h_step * factor
                    else:
                        rejected += 1
                        factor = max(
                            mp.mpf("0.1"),
                            min(mp.mpf("0.5"), mp.mpf("0.9") * (err_norm ** mp.mpf("-0.2"))),
                        )
                        h = h_step * factor
                        if t + h <= t:
                            return unsupported("RK45 step underflowed tolerance target")

        trace = {
            "kind": "approximate",
            "method": "rk45",
            "backend": "forma",
            "mpmath": mp.__version__,
            "domain": domain,
            "precision": digits,
            "atol": scalar(atol_sym),
            "rtol": scalar(rtol_sym),
            "stepLimit": step_limit,
            "acceptedSteps": accepted,
            "rejectedSteps": rejected,
            "nodes": len(node_vals),
            "interpolant": "cubic_hermite",
            "maxLocalErrorRatio": float(max_err_ratio),
            "error": None,
        }
        if min_h is not None:
            trace["minStep"] = scalar(sp.Float(str(min_h), digits))
            trace["maxStep"] = scalar(sp.Float(str(max_h), digits))
            trace["lastStep"] = scalar(sp.Float(str(last_h), digits))
        if vector:
            trace["systemSize"] = m
        elif m > 1:
            trace["order"] = m
        return self._hermite_solution(
            domain, node_t_mp, exact_index, node_vals, mp_vals, mp_derivs, digits, trace, vector, at
        )

    def _trapezoidal_system(self, engine, rhs, x, unknowns, init_vals, options, at):
        """A-stable implicit trapezoidal (Crank-Nicolson) ODE stepper with exact Jacobian Newton."""
        domain = self.domains[0][1]
        m = len(unknowns)
        vector = isinstance(self.applied, tuple)
        atol_sym, rtol_sym = _parse_ode_tolerances(options, at)
        step_limit = _parse_step_limit(options, None, at)
        default_step = (domain.hi - domain.lo) / 100 if domain.hi > domain.lo else sp.S.One
        step = term(options.get("step", scalar(default_step)), at)
        if step.free_symbols or step.is_positive is not True or step.is_finite is not True:
            raise FormaError(at, "E_ARG", "Trapezoidal step must be positive.")
        state_syms, exprs, compiled = self._compile_ode_rhs(rhs, x, unknowns)
        if compiled is None:
            return unsupported("trapezoidal needs an explicit first-order system")
        jac_exprs = [[expr.diff(sym) for sym in state_syms] for expr in exprs]
        jac_compiled = sp.lambdify((x, *state_syms), jac_exprs, "mpmath", dummify=True)
        digits = engine.digits

        def deriv(z, state):
            out = [mp.mpf(v) for v in compiled(z, *state)]
            if not all(mp.isfinite(s) for s in out):
                raise ArithmeticError("nonfinite derivative")
            return out

        def jacobian(z, state):
            raw = jac_compiled(z, *state)
            mat = [[mp.mpf(raw[i][j]) for j in range(m)] for i in range(m)]
            if not all(mp.isfinite(v) for row in mat for v in row):
                raise ArithmeticError("nonfinite Jacobian")
            return mat

        def snapshot(state):
            values = state if vector else state[:1]
            return tuple(sp.Float(str(s), digits) for s in values)

        def kept(vec):
            return tuple(vec if vector else vec[:1])

        taken = 0
        newton_total = 0
        last_step_sym = None
        with mp.workdps(digits + 8):

            def mpnum(val):
                return mp.mpf(str(val.evalf(digits + 8)))

            atol = mpnum(atol_sym)
            rtol = mpnum(rtol_sym)
            t = domain.lo
            t_mp = mpnum(t)
            state = [mpnum(v) for v in init_vals]
            if not all(mp.isfinite(s) for s in state):
                return unsupported("nonfinite trapezoidal initial state")
            try:
                f_cur = deriv(t_mp, state)
            except (ZeroDivisionError, ValueError, TypeError, ArithmeticError):
                return unsupported("nonfinite trapezoidal initial derivative")

            node_t_mp = [t_mp]
            exact_index = {t: 0}
            node_vals = [snapshot(state)]
            mp_vals = [kept(state)]
            mp_derivs = [kept(f_cur)]

            while t < domain.hi:
                if step_limit is not None and taken >= step_limit:
                    return _limit_report(
                        "ODE step limit reached",
                        {
                            "kind": "approximate",
                            "method": "trapezoidal",
                            "backend": "forma",
                            "domain": domain,
                            "step": scalar(step),
                            "stepLimit": step_limit,
                            "steps": taken,
                        },
                    )
                engine.tick(at)
                end = min(t + step, domain.hi)
                if end == t:
                    return unsupported("trapezoidal step is too small to advance time")
                h = mpnum(end - t)
                t_next = mpnum(end)
                u = list(state)
                converged = False
                f_next = None
                for it in range(30):
                    try:
                        f_u = deriv(t_next, u)
                    except (ZeroDivisionError, ValueError, TypeError, ArithmeticError):
                        return unsupported("nonfinite trapezoidal iterate")
                    res = [
                        u[j] - state[j] - h * (f_cur[j] + f_u[j]) / 2
                        for j in range(m)
                    ]
                    res_norm = max(
                        abs(res[j]) / (atol + rtol * max(abs(state[j]), abs(u[j])))
                        for j in range(m)
                    )
                    if res_norm <= 1 and it > 0:
                        f_next = f_u
                        converged = True
                        break
                    try:
                        J = jacobian(t_next, u)
                        A = mp.matrix(
                            [
                                [(1 if i == j else 0) - (h / 2) * J[i][j] for j in range(m)]
                                for i in range(m)
                            ]
                        )
                        rhs_vec = mp.matrix([-r for r in res])
                        delta = [mp.mpf(v) for v in mp.lu_solve(A, rhs_vec)]
                    except (ZeroDivisionError, ValueError, TypeError, ArithmeticError):
                        return unsupported("implicit trapezoidal Jacobian is singular")
                    if not all(mp.isfinite(d) for d in delta):
                        return unsupported("nonfinite trapezoidal Newton step")
                    u = [u[j] + delta[j] for j in range(m)]
                    newton_total += 1
                    step_norm = max(
                        abs(delta[j]) / (atol + rtol * max(abs(state[j]), abs(u[j])))
                        for j in range(m)
                    )
                    if step_norm <= 1:
                        try:
                            f_u2 = deriv(t_next, u)
                        except (ZeroDivisionError, ValueError, TypeError, ArithmeticError):
                            return unsupported("nonfinite trapezoidal iterate")
                        res2 = [
                            u[j] - state[j] - h * (f_cur[j] + f_u2[j]) / 2
                            for j in range(m)
                        ]
                        res_norm2 = max(
                            abs(res2[j]) / (atol + rtol * max(abs(state[j]), abs(u[j])))
                            for j in range(m)
                        )
                        if res_norm2 <= 1:
                            f_next = f_u2
                            converged = True
                            break
                if not converged or f_next is None or not all(mp.isfinite(s) for s in u):
                    return unsupported("implicit trapezoidal Newton iteration failed to converge")
                last_step_sym = end - t
                t = end
                state = u
                f_cur = f_next
                taken += 1
                idx = len(node_t_mp)
                node_t_mp.append(t_next)
                exact_index[t] = idx
                node_vals.append(snapshot(state))
                mp_vals.append(kept(state))
                mp_derivs.append(kept(f_cur))

        trace = {
            "kind": "approximate",
            "method": "trapezoidal",
            "backend": "forma",
            "mpmath": mp.__version__,
            "domain": domain,
            "precision": digits,
            "step": scalar(step),
            "atol": scalar(atol_sym),
            "rtol": scalar(rtol_sym),
            "nodes": len(node_vals),
            "newtonIterations": newton_total,
            "interpolant": "cubic_hermite",
            "error": None,
        }
        if last_step_sym is not None:
            trace["lastStep"] = scalar(last_step_sym)
        if step_limit is not None:
            trace["stepLimit"] = step_limit
        if vector:
            trace["systemSize"] = m
        elif m > 1:
            trace["order"] = m
        return self._hermite_solution(
            domain, node_t_mp, exact_index, node_vals, mp_vals, mp_derivs, digits, trace, vector, at
        )
