import numpy as np
from mpi4py import MPI
from .common import host_buffer


def inputs(layout):
    n, comm = layout.n, layout.comm
    x = np.empty(n, np.float32)
    a = np.empty((layout.m, n), np.float32)
    rng = np.random.default_rng(1204)
    if not comm.rank:
        x[:] = rng.random(n, dtype=np.float32)
        matrix = rng.random((n, n), dtype=np.float32)
        expected = np.empty(n, np.float64)
        for k in range(0, n, 512):
            expected[k:k+512] = matrix[k:k+512].astype(float) @ x.astype(float)
        source = [matrix, layout.counts*n, MPI.FLOAT]
    else:
        source = expected = None
    comm.Scatterv(source, a)
    return a, x, expected


class Matvec:
    def __init__(self, layout, a, x):
        import cupy as cp
        self.l, self.a, self.x = layout, a, x
        self.da = cp.asarray(a)
        self.dx = cp.empty_like(x)
        self.dy = cp.empty(layout.m, dtype=cp.float32)
        self.y = np.empty(layout.m, dtype=np.float32)
        cp.cuda.get_current_stream().synchronize()

    def run(self, mode, timer):
        import cupy as cp
        sync = cp.cuda.get_current_stream().synchronize
        timer.measure("mpi", self.l.comm.Bcast, self.x)
        if mode == "numpy":
            timer.measure("compute", np.dot, self.a, self.x, out=self.y)
        else:
            t = MPI.Wtime()
            if mode == "upload":
                self.da.set(self.a)
            self.dx.set(self.x)
            sync()
            timer.h2d = MPI.Wtime()-t
            t = MPI.Wtime()
            cp.dot(self.da, self.dx, out=self.dy)
            sync()
            timer.compute = MPI.Wtime()-t
            timer.measure("d2h", self.dy.get, out=self.y)
        return timer.measure("mpi", self.l.gather, self.y)


def stream_test(n):
    import cupy as cp
    rng = np.random.default_rng(124)
    a = host_buffer(n*n, np.float32, True).reshape(n,n)
    rng.random(a.shape, dtype=np.float32, out=a)
    pageable = a.copy()
    x = rng.random(n, dtype=np.float32)
    y = host_buffer(n, np.float32, True)
    expected = a @ x
    dx = cp.asarray(x)
    da = cp.empty_like(a)
    dy = cp.empty(n, dtype=cp.float32)
    streams = [cp.cuda.Stream(non_blocking=True) for _ in range(2)]
    cp.cuda.get_current_stream().synchronize()
    records = []
    modes = ["pageable", "pinned", "streams"]
    for trial in range(10):
        for mode in modes:
            count = 2 if mode == "streams" else 1
            source = pageable if mode == "pageable" else a
            begin = MPI.Wtime()
            for i in range(8):
                region = slice(n*i//8, n*(i+1)//8)
                stream = streams[i % count]
                with stream:
                    da[region].set(source[region], stream=stream)
                    cp.dot(da[region], dx, out=dy[region])
                    dy[region].get(out=y[region], stream=stream, blocking=False)
            for stream in streams[:count]:
                stream.synchronize()
            elapsed = MPI.Wtime()-begin
            np.testing.assert_allclose(y, expected, rtol=2e-5, atol=1e-5)
            if trial:
                records.append((n, mode, trial, elapsed))
        modes = modes[1:] + modes[:1]
    return records
