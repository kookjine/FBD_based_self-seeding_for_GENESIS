#!/bin/bash
#PBS -l select=1:ncpus=20:mpiprocs=20
#PBS -N 2D_LUT_GEN
#PBS -q workq
#PBS -r n
#PBS -j oe

cd $PBS_O_WORKDIR || exit 1

NPROC=`wc -l < $PBS_NODEFILE`
PY=/home4/pal/kmoon/anaconda3/envs/PP/bin/python
MPIRUN=/home4/pal/kmoon/anaconda3/envs/PP/bin/mpirun

echo "Running on host: $(hostname)"
echo "Workdir: $PBS_O_WORKDIR"
echo "Nodes:"
cat $PBS_NODEFILE

$MPIRUN -hostfile $PBS_NODEFILE -n $NPROC $PY build_crystalpy_2d_lut.py > build_crystalpy_2d_lut.log
rc=$?
if [ $rc -ne 0 ]; then
  echo "2D LUT generation failed (exit $rc). Stop."
  exit $rc
fi

