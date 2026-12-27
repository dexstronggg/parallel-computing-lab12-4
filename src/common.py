from pathlib import Path
import csv
import numpy as np
from mpi4py import MPI


def activate(comm):
    import cupy as cp
    local = comm.Split_type(MPI.COMM_TYPE_SHARED, key=comm.rank)
    count = cp.cuda.runtime.getDeviceCount()
    if not count:
        raise RuntimeError("CUDA device missing")
    device = cp.cuda.Device(local.rank % count)
    device.use()
    local.Free()
    return device


class Layout:
    def __init__(self, comm, n):
        self.comm, self.n = comm, n
        self.counts = np.full(comm.size, n//comm.size, dtype=np.int32)
        self.counts[:n % comm.size] += 1
        self.start = int(self.counts[:comm.rank].sum())
        self.m = int(self.counts[comm.rank])
        self.rows = slice(self.start, self.start+self.m)

    def gather(self, part):
        full = np.empty(self.n, part.dtype) if not self.comm.rank else None
        dtype = MPI.FLOAT if part.dtype == np.float32 else MPI.DOUBLE
        self.comm.Gatherv(part, [full, self.counts, dtype] if full is not None else None)
        return full


def write(folder, name, headers, rows):
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=True)
    with (root/name).open("w", newline="") as out:
        table = csv.writer(out)
        table.writerow(headers.split())
        table.writerows(rows)


def host_buffer(n, dtype, pinned):
    if not pinned:
        return np.empty(n, dtype)
    import cupy as cp
    memory = cp.cuda.alloc_pinned_memory(max(1, n)*np.dtype(dtype).itemsize)
    return np.frombuffer(memory, dtype=dtype, count=n)


def hello(comm):
    import cupy as cp
    device = activate(comm)
    rank = comm.rank
    a = cp.arange(10, dtype=cp.float32) + rank*100
    result = cp.asnumpy(a*2+1)
    collected = np.empty((comm.size, 10), np.float32) if not rank else None
    comm.Gather(result, collected)
    free, total = device.mem_info
    info = comm.gather((device.id, device.pci_bus_id, free//2**20, total//2**20))
    if not rank:
        for i, (dev, bus, available, capacity) in enumerate(info):
            np.testing.assert_array_equal(collected[i], 200*i+np.arange(1,21,2))
            print(f"rank={i} GPU={dev} PCI={bus} free={available}/{capacity} MiB",
                  collected[i].astype(int).tolist())


if __name__ == "__main__":
    hello(MPI.COMM_WORLD)
