#!/bin/bash
#PBS -l select=15:ncpus=20:mpiprocs=20
#PBS -N genesis
#PBS -q workq
#PBS -r n
#PBS -j oe

# ---------------------------------------------------------------------------
# Single GENESIS4 run for this shot directory.
#
# Nothing below is tied to a particular machine.  Override any of these either
# by exporting them before `qsub`, or by editing the defaults here:
#
#   GENESIS_BIN : genesis4 executable          (default: genesis4 found on PATH)
#   MPIRUN_BIN  : mpirun executable            (default: mpirun found on PATH)
#   INPUT_FILE  : GENESIS4 input in this dir   (default: built_in_10keV.in)
#   LOG_FILE    : stdout/stderr destination    (default: genesis.log)
#   NPROC       : MPI ranks                    (default: lines in $PBS_NODEFILE)
#
# Example on a cluster where genesis4 lives in a conda environment:
#   qsub -v GENESIS_BIN=$CONDA_PREFIX/bin/genesis4,MPIRUN_BIN=$CONDA_PREFIX/bin/mpirun genesis.sh
# ---------------------------------------------------------------------------
GENESIS_BIN="${GENESIS_BIN:-genesis4}"
MPIRUN_BIN="${MPIRUN_BIN:-mpirun}"
INPUT_FILE="${INPUT_FILE:-built_in_10keV.in}"
LOG_FILE="${LOG_FILE:-genesis.log}"

cd "${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}" || exit 1

if [[ -n "${PBS_NODEFILE:-}" && -f "$PBS_NODEFILE" ]]; then
    NPROC="${NPROC:-$(wc -l < "$PBS_NODEFILE")}"
    HOSTFILE_OPT=(-hostfile "$PBS_NODEFILE")
else
    # Interactive / non-PBS run: fall back to a local run.
    NPROC="${NPROC:-1}"
    HOSTFILE_OPT=()
fi

command -v "$MPIRUN_BIN"  >/dev/null 2>&1 || { echo "ERROR: mpirun not found: $MPIRUN_BIN (set MPIRUN_BIN)"   >&2; exit 1; }
command -v "$GENESIS_BIN" >/dev/null 2>&1 || { echo "ERROR: genesis4 not found: $GENESIS_BIN (set GENESIS_BIN)" >&2; exit 1; }
[[ -f "$INPUT_FILE" ]] || { echo "ERROR: input file not found: $INPUT_FILE (set INPUT_FILE)" >&2; exit 1; }

echo "Running on host : $(hostname)"
echo "Workdir         : $(pwd)"
echo "GENESIS_BIN     : $GENESIS_BIN"
echo "INPUT_FILE      : $INPUT_FILE"
echo "NPROC           : $NPROC"

"$MPIRUN_BIN" "${HOSTFILE_OPT[@]}" -n "$NPROC" "$GENESIS_BIN" "$INPUT_FILE" > "$LOG_FILE" 2>&1
