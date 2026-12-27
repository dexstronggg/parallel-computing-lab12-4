from mpi4py import MPI
import numpy as np
from .common import activate, Layout, write
from .solver import Solver, Timer, system, verify
from .matvec import inputs, Matvec


def check(comm):
    activate(comm)
    records = []
    for n in (2, 37, 1003):
        layout = Layout(comm, n)
        a, b, truth = system(layout)
        matrix = np.vstack(comm.allgather(a))
        target = np.concatenate(comm.allgather(b))
        ref = np.linalg.solve(matrix, target)
        for mode in ("numpy", "cupy", "pinned"):
            task = Solver(layout, a, b, mode)
            for rt, at, lim, reason in [(1e-11, 0, 500, "relative"),
                                         (0, 1e-7, 500, "absolute"),
                                         (0, 0, 1, "limit")]:
                if n == 2 and (lim == 1 or at):
                    continue
                x, it, why = task.solve(Timer(), rt, at, lim)
                res, err, edge = verify(layout, a, b, truth, x)
                if lim == 1:
                    assert why == reason and it == 1
                elif at:
                    assert why == reason and res*np.linalg.norm(target) <= at*1.001
                else:
                    assert why in ("relative", "absolute") and res < 1.01e-11
                    if not comm.rank:
                        np.testing.assert_allclose(x, ref, rtol=1e-8, atol=1e-9)
                records.append((n, comm.size, mode, rt, at, lim, why, it, res, err, edge))
            zero = Solver(layout, a, np.zeros_like(b), mode)
            x, it, why = zero.solve(Timer())
            assert it == 0 and why == "absolute"
            if not comm.rank:
                assert not x.any()
        a, vector, answer = inputs(layout)
        op = Matvec(layout, a, vector)
        for mode in ("numpy", "cupy", "upload"):
            actual = op.run(mode, Timer())
            if not comm.rank:
                np.testing.assert_allclose(actual, answer, rtol=2e-5, atol=1e-5)
    if not comm.rank:
        write("report/check", f"p{comm.size}.csv",
              "n p mode rtol atol limit reason steps residual error boundary", records)
        print("OK", comm.size)


if __name__ == "__main__":
    check(MPI.COMM_WORLD)
