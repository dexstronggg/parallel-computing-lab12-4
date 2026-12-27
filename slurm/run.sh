#!/bin/bash
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p report/cluster
run() {
    local nodes=$1
    shift
    srun --exact --mpi="${MPI_PLUGIN:-pmi2}" -N "$nodes" -n "$nodes" --ntasks-per-node=1 --gres=gpu:1 python -m mpi4py -m "$@"
}
run 2 src.common > report/cluster/hello.txt
for p in 1 2 4; do
    run "$p" src.measure --cluster
done
python -m src.analyze --cluster
