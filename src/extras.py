import gc
import time
import cupy as cp
import pynvml as nv
from mpi4py import MPI
from .common import Layout, activate, write
from .matvec import inputs, Matvec, stream_test
from .solver import Solver, Timer, system


def sample(task, n, handle):
    layout = Layout(MPI.COMM_WORLD, n)
    if task == "ax":
        a, x, _ = inputs(layout)
        op = Matvec(layout, a, x)
        run = lambda: op.run("cupy", Timer())
    else:
        a, b, _ = system(layout)
        op = Solver(layout, a, b, "cupy")
        run = lambda: op.solve(Timer())
    run()
    start = time.perf_counter()
    last = 0.8
    rows = []
    while last < 3.5:
        run()
        elapsed = time.perf_counter()-start
        if elapsed-last >= .2:
            rows.append((task, n, elapsed, nv.nvmlDeviceGetUtilizationRates(handle).gpu))
            last = elapsed
    return rows


if __name__ == "__main__":
    comm = MPI.COMM_WORLD
    if comm.size != 1:
        raise ValueError("Run with one process")
    device = activate(comm)
    nv.nvmlInit()
    try:
        handle = nv.nvmlDeviceGetHandleByPciBusId(device.pci_bus_id)
        samples, streams = [], []
        for n in (512, 2000, 4096, 10000):
            streams.extend(stream_test(n))
            write("report", "streams.csv", "n mode trial seconds", streams)
            for task in ("ax", "cg"):
                samples.extend(sample(task, n, handle))
                write("report", "utilization.csv", "task n seconds gpu_pct", samples)
                gc.collect()
                cp.get_default_memory_pool().free_all_blocks()
                cp.get_default_pinned_memory_pool().free_all_blocks()
                print(n, task, flush=True)
    finally:
        nv.nvmlShutdown()
