#!/bin/bash
#PBS -l select=1:mpiprocs=1
#PBS -N fbd_filtering
#PBS -q workq
#PBS -r n
#PBS -j oe

# ---------------------------------------------------------------------------
# FBD filtering of one GENESIS field dump.
#
# This step is single-process on purpose: run_fbd_filtering.py refuses to run
# under mpirun with more than one rank.  MPI is used only when generating the
# 2D crystal LUT (scripts/build_crystalpy_2d_lut.sh).
#
# Override with environment variables (or edit the defaults here):
#
#   PYTHON_BIN : python interpreter that has numpy/scipy/h5py/crystalpy/xraylib
#                (default: python3 on PATH -- activate your conda env first)
#   LOG_FILE   : stdout/stderr destination   (default: fbd_filtering.log)
#
# The input/output field paths live in run_fbd_filtering.py and can also be
# overridden with FBD_INPUT_H5 / FBD_OUTPUT_H5 / FBD_CHICANE_LATTICE_PATH.
# ---------------------------------------------------------------------------
PYTHON_BIN="${PYTHON_BIN:-python3}"
LOG_FILE="${LOG_FILE:-fbd_filtering.log}"

cd "${PBS_O_WORKDIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}" || exit 1

command -v "$PYTHON_BIN" >/dev/null 2>&1 || { echo "ERROR: python not found: $PYTHON_BIN (set PYTHON_BIN)" >&2; exit 1; }

echo "Running on host: $(hostname)"
echo "Workdir: $(pwd)"
echo "PYTHON_BIN: $PYTHON_BIN"
if [ -n "${PBS_NODEFILE:-}" ] && [ -f "$PBS_NODEFILE" ]; then
  echo "Nodes:"
  cat "$PBS_NODEFILE"
fi

echo "Field filtering is single-process. MPI is used only for 2D LUT generation."
"$PYTHON_BIN" run_fbd_filtering.py > "$LOG_FILE" 2>&1
rc=$?
if [ $rc -ne 0 ]; then
  echo "FBD filtering failed (exit $rc). See ${LOG_FILE}. Stop."
  exit $rc
fi
