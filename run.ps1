$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:I_MPI_FABRICS = 'shm'
$env:I_MPI_PIN = '0'
$env:I_MPI_WAIT_MODE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
New-Item -ItemType Directory -Force report | Out-Null
mpiexec -n 2 python -m mpi4py -m src.common | Set-Content -Encoding ascii report/hello.txt
if($LASTEXITCODE){throw 'Hello'}
foreach($p in 1,2,4){
    mpiexec -n $p python -m mpi4py -m src.check
    if($LASTEXITCODE){throw "Check p=$p"}
}
foreach($p in 1,2,4){
    mpiexec -n $p python -m mpi4py -m src.measure
    if($LASTEXITCODE){throw "Benchmark p=$p"}
}
mpiexec -n 1 python -m mpi4py -m src.extras
if($LASTEXITCODE){throw 'GPU measurements'}
python -m src.analyze
if($LASTEXITCODE){throw 'Analysis'}
