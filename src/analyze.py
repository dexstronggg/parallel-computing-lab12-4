from pathlib import Path
import argparse
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .common import write


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def draw(name):
    fig.tight_layout()
    fig.savefig(root/name, dpi=160, bbox_inches="tight")
    plt.close(fig)


parser = argparse.ArgumentParser()
parser.add_argument("--cluster", action="store_true")
cluster = parser.parse_args().cluster
root = Path("report/cluster" if cluster else "report")
source = root if cluster else root/"raw"
sizes = [512, 2000, 4096, 10000]
ps = [1, 2, 4]
tasks = {"ax": "Умножение матрицы на вектор", "cg": "Метод сопряжённых градиентов"}
names = {"numpy": "NumPy", "cupy": "CuPy", "pinned": "CuPy · закреплённая память",
         "upload": "CuPy · с загрузкой матрицы"}
data = {}
for p in ps:
    raw = read(source/f"p{p}.csv")
    assert len(raw) == 216
    for row in raw:
        assert int(row["devices"]) == (p if cluster else 1) and int(row["p"]) == p
        key = row["task"], int(row["n"]), p, row["mode"]
        data.setdefault(key, []).append(row)


def times(key, field="total"):
    return np.array([float(r[field])*1000 for r in data[key]])


def med(*key):
    return np.median(times(key))


table = []
for key, group in data.items():
    task, n, p, mode = key
    assert sorted(int(r["trial"]) for r in group) == list(range(1,10))
    q1, t, q3 = np.percentile(times(key), [25, 50, 75])
    scale = med(task, n, 1, mode)/t
    middle = np.argsort(times(key))[4]
    parts = [times(key, field)[middle] for field in ("compute", "mpi", "h2d", "d2h")]
    table.append([*key, t, q1, q3, *parts, t-sum(parts),
                  med(task, n, p, "numpy")/t, scale, scale/p])
write(root, "summary.csv",
      "task n p mode ms q1 q3 compute mpi h2d d2h other vs_numpy speedup efficiency", table)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .22, "font.size": 10})
for task, title in tasks.items():
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, p in zip(axes, ps):
        for mode in ("numpy", "cupy", "upload" if task == "ax" else "pinned"):
            lo, m, hi = np.array([np.percentile(times((task,n,p,mode)), [25,50,75])
                                  for n in sizes]).T
            ax.plot(list(map(str, sizes)), m, "o-", label=names[mode])
            ax.fill_between(range(4), lo, hi, alpha=.12)
        ax.set_yscale("log")
        ax.set_title(f"p = {p}")
        ax.set_xlabel("Порядок матрицы")
    axes[0].set_ylabel("Время, мс · логарифмическая шкала")
    axes[0].legend(fontsize=8)
    fig.suptitle(title)
    draw(task+".png")
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, task in zip(axes, tasks):
    for mode in ("numpy", "cupy"):
        ax.plot(ps, [med(task,10000,1,mode)/med(task,10000,p,mode) for p in ps],
                "o-", label=names[mode])
    ax.axhline(1, color="grey", ls="--")
    ax.set_xticks(ps)
    ax.set_xlabel("Число узлов с отдельной GPU" if cluster else "Число процессов MPI · одна GPU")
    ax.set_title(tasks[task])
    ax.legend()
axes[0].set_ylabel("Ускорение относительно одного процесса")
fig.suptitle("Масштабирование при N = 10 000")
draw("scaling.png")
if not cluster:
    stream = read(root/"streams.csv")
    samples = read(root/"utilization.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11,4))
    x = np.arange(4)
    for i, (mode, label) in enumerate(zip(("pageable", "pinned", "streams"),
                                         ("Обычная память", "Закреплённая", "Закреплённая · 2 потока"))):
        values = [np.median([1000*float(r["seconds"]) for r in stream
                             if int(r["n"]) == n and r["mode"] == mode]) for n in sizes]
        axes[0].bar(x+.26*(i-1), values, .25, label=label)
        print(mode, np.round(values, 4))
    for i, task in enumerate(tasks):
        values = [np.mean([float(r["gpu_pct"]) for r in samples
                           if int(r["n"]) == n and r["task"] == task]) for n in sizes]
        axes[1].bar(x+.36*(i-.5), values, .35, label=tasks[task])
        print(task, np.round(values, 1))
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Время, мс · логарифмическая шкала")
    axes[0].set_title("Передача и обработка восьми блоков")
    axes[1].set_title("Загрузка GPU при повторных запусках")
    axes[1].set_ylabel("Среднее по NVML, %")
    axes[1].set_ylim(0, 130)
    axes[1].set_yticks(range(0,101,20))
    for ax in axes:
        ax.set_xticks(x, sizes)
        ax.set_xlabel("Порядок матрицы")
        ax.legend(fontsize=8)
    draw("extras.png")
