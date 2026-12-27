import numpy as np
from mpi4py import MPI
from .common import host_buffer


def system(layout):
    n = layout.n
    indices = np.arange(n)
    truth = (indices % 29 - 14)/14
    truth[0], truth[-1] = -1, 1
    a = np.empty((layout.m, n))
    for i, k in enumerate(indices[layout.rows]):
        if k == 0 or k == n-1:
            a[i] = 0
            a[i, k] = 1
        else:
            a[i] = 1.0/(n+np.abs(indices-k))
            a[i, 0] = a[i, -1] = 0
            a[i, k] = 1+3*(k % 17)/16
    return a, a @ truth, truth


class Timer:
    def __init__(self):
        self.mpi = self.h2d = self.d2h = self.compute = 0.

    def measure(self, key, fn, *args, **kwargs):
        start = MPI.Wtime()
        result = fn(*args, **kwargs)
        setattr(self, key, getattr(self, key) + MPI.Wtime()-start)
        return result


class Solver:
    def __init__(self, layout, a, b, mode):
        self.layout = layout
        self.gpu = mode != "numpy"
        if self.gpu:
            import cupy as xp
        else:
            xp = np
        self.xp = xp
        self.a, self.b = xp.asarray(a), xp.asarray(b)
        pin = mode == "pinned"
        self.part = host_buffer(layout.m, np.float64, pin)
        self.full = host_buffer(layout.n, np.float64, pin)
        self.device = xp.empty(layout.n)
        self.scalar = np.empty(1)
        self.sync()

    def sync(self):
        if self.gpu:
            self.xp.cuda.get_current_stream().synchronize()

    def dot(self, u, v, timer):
        t = MPI.Wtime()
        local = self.xp.dot(u, v)
        self.sync()
        timer.compute += MPI.Wtime()-t
        if self.gpu:
            timer.measure("d2h", local.reshape(1).get, out=self.scalar)
        else:
            self.scalar[0] = local
        timer.measure("mpi", self.layout.comm.Allreduce,
                      MPI.IN_PLACE, self.scalar, op=MPI.SUM)
        return self.scalar[0].item()

    def multiply(self, p, timer):
        if self.gpu:
            timer.measure("d2h", p.get, out=self.part)
        timer.measure("mpi", self.layout.comm.Allgatherv,
                      self.part if self.gpu else p,
                      [self.full, self.layout.counts, MPI.DOUBLE])
        if self.gpu:
            t = MPI.Wtime()
            self.device.set(self.full)
            self.sync()
            timer.h2d += MPI.Wtime()-t
        t = MPI.Wtime()
        q = self.xp.dot(self.a, self.device if self.gpu else self.full)
        self.sync()
        timer.compute += MPI.Wtime()-t
        return q

    def solve(self, timer, rtol=1e-11, atol=0., limit=500):
        if min(rtol, atol, limit) < 0:
            raise ValueError("Negative tolerance or iteration limit")
        x = self.xp.zeros_like(self.b)
        r = self.b.copy()
        p = r.copy()
        self.sync()
        rho = self.dot(r, r, timer)
        threshold = rtol**2*rho
        if not np.isfinite(rho):
            raise ArithmeticError("Invalid RHS")
        step = 0
        while rho > max(atol**2, threshold) and step < limit:
            q = self.multiply(p, timer)
            denominator = self.dot(p, q, timer)
            if not np.isfinite(denominator) or denominator <= 0:
                raise ArithmeticError("Invalid curvature")
            alpha = rho/denominator
            t = MPI.Wtime()
            x += alpha*p
            r -= alpha*q
            self.sync()
            timer.compute += MPI.Wtime()-t
            new = self.dot(r, r, timer)
            if not np.isfinite(new):
                raise ArithmeticError("Invalid residual")
            step += 1
            if new > max(atol**2, threshold) and step < limit:
                t = MPI.Wtime()
                p = r + (new/rho)*p
                self.sync()
                timer.compute += MPI.Wtime()-t
            rho = new
        reason = "absolute" if rho <= atol**2 else "relative" if rho <= threshold else "limit"
        if self.gpu:
            timer.measure("d2h", x.get, out=self.part)
        answer = timer.measure("mpi", self.layout.gather, self.part if self.gpu else x)
        return answer, step, reason


def verify(layout, a, b, truth, answer):
    if layout.comm.rank:
        answer = np.empty(layout.n)
    layout.comm.Bcast(answer)
    diff = a @ answer - b
    norms = np.array([diff @ diff, b @ b])
    layout.comm.Allreduce(MPI.IN_PLACE, norms)
    residual = np.sqrt(norms[0]/(norms[1] or 1))
    error = np.linalg.norm(answer-truth)/(np.linalg.norm(truth) or 1)
    boundary = np.max(np.abs(answer[[0,-1]]-truth[[0,-1]]))
    return residual, error, boundary
