#!/bin/bash
#PBS -l select=1:mpiprocs=1
#PBS -N fbd_filtering
#PBS -q workq
#PBS -r n
#PBS -j oe

cd "$PBS_O_WORKDIR" || exit 1

PY=/home4/pal/kmoon/anaconda3/envs/PP/bin/python

echo "Running on host: $(hostname)"
echo "Workdir: $PBS_O_WORKDIR"
if [ -n "$PBS_NODEFILE" ] && [ -f "$PBS_NODEFILE" ]; then
  echo "Nodes:"
  cat "$PBS_NODEFILE"
fi

echo "Field filtering is single-process. MPI is used only for 2D LUT generation."
"$PY" run_fbd_filtering.py > fbd_filtering.log 2>&1
rc=$?
if [ $rc -ne 0 ]; then
  echo "FBD filtering failed (exit $rc). Stop."
  exit $rc
fi
