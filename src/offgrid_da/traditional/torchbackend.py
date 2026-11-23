"""Torch (GPU) backend mirroring the numpy traditional-DA operators.

Same mathematics as obsops/spherical/background_error/var3d, executed with
torch tensors for speed on the full grid. Verified against the numpy backend
in tests (agreement to float64 round-off). float64 throughout.
"""
from __future__ import annotations

import numpy as np
import torch

from .spherical import normalized_legendre, NLAT, NLON
from .background_error import GROUPS


class TorchObsOperator:
    def __init__(self, np_operator, device):
        o = np_operator
        self.device = device
        self.p = o.p
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64, device=device)
        ti = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.long, device=device)
        self.idx00, self.idx01 = ti(o.idx00), ti(o.idx01)
        self.idx10, self.idx11 = ti(o.idx10), ti(o.idx11)
        self.w00, self.w01 = t(o.w00), t(o.w01)
        self.w10, self.w11 = t(o.w10), t(o.w11)

    def forward(self, state):
        flat = state.reshape(-1)
        return (self.w00 * flat[self.idx00] + self.w01 * flat[self.idx01]
                + self.w10 * flat[self.idx10] + self.w11 * flat[self.idx11])

    def adjoint(self, values):
        flat = torch.zeros(82 * NLAT * NLON, dtype=torch.float64, device=self.device)
        flat.index_add_(0, self.idx00, values * self.w00)
        flat.index_add_(0, self.idx01, values * self.w01)
        flat.index_add_(0, self.idx10, values * self.w10)
        flat.index_add_(0, self.idx11, values * self.w11)
        return flat.reshape(82, NLAT, NLON)


class TorchSphericalCorrelation:
    def __init__(self, np_operator, device):
        self.device = device
        self.nmax = np_operator.nmax
        self.P = torch.as_tensor(np_operator.P, dtype=torch.float64, device=device)
        self.Pc = self.P.to(torch.complex128)
        self.sqrt_spectrum = torch.as_tensor(np_operator.sqrt_spectrum, dtype=torch.float64, device=device)
        self.invsqrt_diag = torch.as_tensor(np_operator._invsqrt_diag, dtype=torch.float64, device=device)

    def _raw_apply(self, fields):
        F = torch.fft.rfft(fields, dim=-1)[..., : self.nmax + 1] / NLON
        coef = torch.matmul(self.Pc.permute(0, 2, 1), F.permute(2, 1, 0))
        coef = coef * self.sqrt_spectrum[None, :, None]
        G = torch.matmul(self.Pc, coef).permute(2, 1, 0)
        spec = torch.zeros(G.shape[:-1] + (NLON // 2 + 1,), dtype=torch.complex128, device=self.device)
        spec[..., 0] = G[..., 0] * NLON
        spec[..., 1:self.nmax + 1] = G[..., 1:] * (NLON / 2)
        return torch.fft.irfft(spec, n=NLON, dim=-1)

    def apply(self, fields):
        return self._raw_apply(fields) * self.invsqrt_diag[None, :, None]

    def apply_adjoint(self, y):
        return self._raw_apply(y * self.invsqrt_diag[None, :, None])


class TorchBackgroundError:
    def __init__(self, np_bmodel, device):
        self.device = device
        self.std = torch.as_tensor(np_bmodel.std_field, dtype=torch.float64, device=device)
        self.corr_sqrt = torch.as_tensor(np_bmodel.corr_sqrt, dtype=torch.float64, device=device)
        self.ops = [TorchSphericalCorrelation(op, device) for op in np_bmodel.operators]
        self.groups = [(name, torch.as_tensor(ix, dtype=torch.long, device=device)) for name, ix in GROUPS]

    def _horizontal(self, fields, adjoint=False):
        out = torch.empty_like(fields)
        for g, (_, ix) in enumerate(self.groups):
            out[ix] = self.ops[g].apply_adjoint(fields[ix]) if adjoint else self.ops[g].apply(fields[ix])
        return out

    def apply_sqrt(self, v):
        w = self._horizontal(v)
        u = (self.corr_sqrt @ w.reshape(82, -1)).reshape(82, NLAT, NLON)
        return self.std * u

    def apply_sqrt_adjoint(self, y):
        u = self.std * y
        w = (self.corr_sqrt.T @ u.reshape(82, -1)).reshape(82, NLAT, NLON)
        return self._horizontal(w, adjoint=True)


class TorchThreeDVar:
    """PCG 3D-Var identical to var3d.ThreeDVar but on torch tensors."""

    def __init__(self, torch_bmodel, torch_obs, r_inv, background, obs_values,
                 tol=1e-4, max_iter=200):
        self.B = torch_bmodel
        self.H = torch_obs
        self.r_inv = torch.as_tensor(np.asarray(r_inv), dtype=torch.float64, device=torch_bmodel.device)
        self.xb = torch.as_tensor(np.asarray(background), dtype=torch.float64, device=torch_bmodel.device)
        self.y = torch.as_tensor(np.asarray(obs_values), dtype=torch.float64, device=torch_bmodel.device)
        self.tol, self.max_iter = float(tol), int(max_iter)
        self.hb = self.H.forward(self.xb) if self.H.p else torch.zeros(0, dtype=torch.float64, device=self.xb.device)

    def _grad(self, v):
        if self.H.p:
            r = self.hb + self.H.forward(self.B.apply_sqrt(v)) - self.y
            g = v + self.B.apply_sqrt_adjoint(self.H.adjoint(self.r_inv * r))
            jo = 0.5 * torch.dot(self.r_inv * r, r)
        else:
            g = v.clone()
            jo = torch.zeros((), dtype=torch.float64, device=v.device)
        return g, 0.5 * torch.dot(v.reshape(-1), v.reshape(-1)) + jo

    def minimize(self):
        import time
        t0 = time.perf_counter()
        v = torch.zeros_like(self.xb)
        diag = {"iterations": 0, "termination": "no_observations", "J0": None,
                "J_final": None, "grad_norm_history": [], "J_history": [], "wall_seconds": 0.0}
        if self.H.p == 0:
            diag["wall_seconds"] = time.perf_counter() - t0
            return self.xb.clone(), v, diag
        g, J = self._grad(v)
        g0 = torch.linalg.norm(g)
        diag["J0"] = float(J)
        diag["grad_norm_history"].append(float(g0))
        diag["J_history"].append(float(J))
        if float(g0) == 0.0:
            diag.update(termination="zero_initial_gradient", J_final=float(J),
                        wall_seconds=time.perf_counter() - t0)
            return self.xb + self.B.apply_sqrt(v), v, diag
        p = -g.clone()
        reason = "max_iterations"
        for it in range(1, self.max_iter + 1):
            if self.H.p:
                Hp = self.H.forward(self.B.apply_sqrt(p))
                pHp = torch.dot(p.reshape(-1), p.reshape(-1)) + torch.dot(self.r_inv * Hp, Hp)
            else:
                pHp = torch.dot(p.reshape(-1), p.reshape(-1))
            if float(pHp) <= 0:
                reason = "nonpositive_curvature"
                break
            gg = torch.dot(g.reshape(-1), g.reshape(-1))
            alpha = gg / pHp
            v = v + alpha * p
            g_new, J = self._grad(v)
            gn = torch.linalg.norm(g_new)
            diag["grad_norm_history"].append(float(gn))
            diag["J_history"].append(float(J))
            diag["iterations"] = it
            if float(gn) <= self.tol * float(g0):
                reason = "gradient_tolerance"
                g = g_new
                break
            beta = torch.dot(g_new.reshape(-1), g_new.reshape(-1)) / gg
            p = -g_new + beta * p
            g = g_new
        diag["termination"] = reason
        diag["J_final"] = float(J)
        diag["final_relative_grad"] = float(torch.linalg.norm(g)) / float(g0)
        diag["wall_seconds"] = time.perf_counter() - t0
        return self.xb + self.B.apply_sqrt(v), v, diag
