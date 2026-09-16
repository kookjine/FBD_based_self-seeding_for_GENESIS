#!/bin/bash
#PBS -l select=1:ncpus=20:mpiprocs=20
#PBS -N 2D_LUT_GEN
#PBS -q workq
#PBS -r n
#PBS -j oe

# ---------------------------------------------------------------------------
# Build the 2D (photon-energy x crystal-pitch) complex crystal LUT with MPI.
# This is the only MPI-parallel Python step in the pipeline.
#
# Override with environment variables (or edit the defaults here):
#
#   PYTHON_BIN : python interpreter with crystalpy/xraylib/mpi4py
#                (default: python3 on PATH -- activate your conda env first)
#   MPIRUN_BIN : mpirun executable       (default: mpirun on PATH)
#   NPROC      : MPI ranks               (default: lines in $PBS_NODEFILE)
#   LOG_FILE   : stdout destination      (default: build_crystalpy_2d_lut.log)
#
# The crystal/grid parameters themselves are set in the __main__ block of
# build_crystalpy_2d_lut.py.
# ---------------------------------------------------------------------------
PYTHON_BIN="${PYTHON_BIN:-python3}"
MPIRUN_BIN="${MPIRUN_BIN:-mpirun}"
LOG_FILE="${LOG_FILE:-build_crystalpy_2d_lut.log}"

cd "${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}" || exit 1

command -v "$PYTHON_BIN" >/dev/null 2>&1 || { echo "ERROR: python not found: $PYTHON_BIN (set PYTHON_BIN)" >&2; exit 1; }
command -v "$MPIRUN_BIN" >/dev/null 2>&1 || { echo "ERROR: mpirun not found: $MPIRUN_BIN (set MPIRUN_BIN)" >&2; exit 1; }

if [ -n "${PBS_NODEFILE:-}" ] && [ -f "$PBS_NODEFILE" ]; then
  NPROC="${NPROC:-$(wc -l < "$PBS_NODEFILE")}"
  HOSTFILE_OPT=(-hostfile "$PBS_NODEFILE")
  echo "Nodes:"
  cat "$PBS_NODEFILE"
else
  NPROC="${NPROC:-1}"
  HOSTFILE_OPT=()
fi

echo "Running on host: $(hostname)"
echo "Workdir: $(pwd)"
echo "NPROC: $NPROC"

"$MPIRUN_BIN" "${HOSTFILE_OPT[@]}" -n "$NPROC" "$PYTHON_BIN" build_crystalpy_2d_lut.py > "$LOG_FILE" 2>&1
rc=$?
if [ $rc -ne 0 ]; then
  echo "2D LUT generation failed (exit $rc). See ${LOG_FILE}. Stop."
  exit $rc
fi
