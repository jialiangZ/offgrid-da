"""Static multivariate 3D-Var on the full 82-channel state.

Minimizes J(x) = 1/2 (x-xb)^T B^-1 (x-xb) + 1/2 (y-H x)^T R^-1 (y-H x)
via the control-variable transform x = xb + L v (B = L L^T):

    J(v) = 1/2 v^T v + 1/2 (H xb + H L v - y)^T R^-1 (H xb + H L v - y)

H is linear (bilinear interpolation), so J is quadratic and preconditioned
conjugate gradient in v-space (identity preconditioner = B^-1 preconditioning)
is the appropriate Krylov solver. No dense state-space matrix is formed.

Diagnostics: J trajectory, gradient norms, iteration count, termination reason.
Empty observations -> analysis == background exactly. No increment clipping or
other hidden post-processing is applied.
"""
from __future__ import annotations

import time

import numpy as np


class ThreeDVar:
    def __init__(self, bmodel, obs_operator, r_inv, background, obs_values,
                 tol=1e-4, max_iter=200):
        self.B = bmodel
        self.H = obs_operator
        self.r_inv = np.asarray(r_inv, dtype=np.float64)  # [p], 1/sigma^2
        self.xb = np.asarray(background, dtype=np.float64)
        self.y = np.asarray(obs_values, dtype=np.float64)
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        if self.r_inv.shape != (len(self.H),) or self.y.shape != (len(self.H),):
            raise ValueError("R/observation dimension mismatch")
        if not (self.r_inv > 0).all():
            raise ValueError("R must be positive definite (diagonal)")
        self.hb = self.H.forward(self.xb) if len(self.H) else np.zeros(0)

    def _grad(self, v):
        if len(self.H):
            r = self.hb + self.H.forward(self.B.apply_sqrt(v)) - self.y
            g = v + self.B.apply_sqrt_adjoint(self.H.adjoint(self.r_inv * r))
            jo = 0.5 * float(np.dot(self.r_inv * r, r))
        else:
            g = v.copy()
            jo = 0.0
        return g, 0.5 * float(np.dot(v.ravel(), v.ravel())) + jo

    def minimize(self):
        t0 = time.perf_counter()
        v = np.zeros_like(self.xb)
        diag = {"iterations": 0, "termination": "no_observations", "J0": None,
                "J_final": None, "grad_norm_history": [], "J_history": [],
                "wall_seconds": 0.0}
        if len(self.H) == 0:
            diag["wall_seconds"] = time.perf_counter() - t0
            return self.xb.copy(), v, diag
        g, J = self._grad(v)
        g0 = float(np.linalg.norm(g))
        diag["J0"] = J
        diag["grad_norm_history"].append(g0)
        diag["J_history"].append(J)
        if g0 == 0.0:
            diag.update(termination="zero_initial_gradient", J_final=J,
                        wall_seconds=time.perf_counter() - t0)
            return self.xb + self.B.apply_sqrt(v), v, diag
        p = -g.copy()
        reason = "max_iterations"
        for it in range(1, self.max_iter + 1):
            if len(self.H):
                Hp = self.H.forward(self.B.apply_sqrt(p))
                pHp = float(np.dot(p.ravel(), p.ravel()) + np.dot(self.r_inv * Hp, Hp))
            else:
                pHp = float(np.dot(p.ravel(), p.ravel()))
            if pHp <= 0:
                reason = "nonpositive_curvature"
                break
            gg = float(np.dot(g.ravel(), g.ravel()))
            alpha = gg / pHp
            v += alpha * p
            g_new, J = self._grad(v)
            gn = float(np.linalg.norm(g_new))
            diag["grad_norm_history"].append(gn)
            diag["J_history"].append(J)
            diag["iterations"] = it
            if gn <= self.tol * g0:
                reason = "gradient_tolerance"
                g = g_new
                break
            beta = float(np.dot(g_new.ravel(), g_new.ravel())) / gg
            p = -g_new + beta * p
            g = g_new
        diag["termination"] = reason
        diag["J_final"] = J
        diag["final_relative_grad"] = float(np.linalg.norm(g)) / g0
        diag["wall_seconds"] = time.perf_counter() - t0
        analysis = self.xb + self.B.apply_sqrt(v)
        return analysis, v, diag
