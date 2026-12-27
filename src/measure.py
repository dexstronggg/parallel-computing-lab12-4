import argparse
import gc
import numpy as np
from mpi4py import MPI
from .common import Layout, activate, write
from .matvec import inputs, Matvec
from .solver import Solver, Timer, system, verify


def benchmark(comm, n, cg, gpu_count):
    layout = Layout(comm, n)
    if cg:
        a, b, truth = system(layout)
        modes = ["numpy", "cupy", "pinned"]
        solvers = {m: Solver(layout, a, b, m) for m in modes[:2]}
        solvers["pinned"] = Solver(layout, solvers["cupy"].a, b, "pinned")
    else:
        a, x, expected = inputs(layout)
        op = Matvec(layout, a, x)
        modes = ["numpy", "cupy", "upload"]
    rows = []
    for trial in range(10):
        for mode in modes:
            timer = Timer()
            comm.Barrier()
            start = MPI.Wtime()
            if cg:
                result, it, why = solvers[mode].solve(timer)
            else:
                result = op.run(mode, timer)
                it, why = 1, "done"
            elapsed = MPI.Wtime()-start
            samples = comm.gather((elapsed, timer.compute, timer.mpi, timer.h2d, timer.d2h))
            if cg:
                residual, error, boundary = verify(layout, a, b, truth, result)
                if why == "limit" or not (residual <= 1.01e-11 and error < 1e-8 and boundary < 1e-8):
                    raise ArithmeticError((mode, n, residual, error, boundary))
            elif not comm.rank:
                np.testing.assert_allclose(result, expected, rtol=2e-5, atol=1e-5)
                error = np.max(np.abs(result-expected))
                residual = boundary = 0.
            if trial and not comm.rank:
                rows.append(["cg" if cg else "ax", n, comm.size, gpu_count,
                             mode, trial, *max(samples), it, why, residual, error, boundary])
        modes = modes[1:] + modes[:1]
    return rows


if __name__ == "__main__":
    import cupy as cp
    parser = argparse.ArgumentParser()
    parser.add_argument("--cluster", action="store_true")
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    device = activate(comm)
    gpu_count = len(set(comm.allgather((MPI.Get_processor_name(), device.pci_bus_id))))
    if args.cluster and gpu_count != comm.size:
        raise RuntimeError("One separate GPU per MPI process is required")
    root = "report/cluster" if args.cluster else "report/raw"
    records = []
    for cg in (False, True):
        for n in (512, 2000, 4096, 10000):
            records.extend(benchmark(comm, n, cg, gpu_count))
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
            if not comm.rank:
                print(comm.size, "cg" if cg else "ax", n, "OK", flush=True)
                write(root, f"p{comm.size}.csv",
                      "task n p devices mode trial total compute mpi h2d d2h steps stop residual error boundary",
                      records)
