#!/bin/bash

#PBS -l select=15:ncpus=20:mpiprocs=20
#PBS -N genesis
#PBS -q workq
#PBS -r n
#PBS -j oe

NPROC=`wc -l < $PBS_NODEFILE`

cd $PBS_O_WORKDIR

/home4/pal/kmoon/anaconda3/envs/genesis4/bin/mpirun -hostfile $PBS_NODEFILE -n $NPROC /home4/pal/kmoon/anaconda3/envs/genesis4/bin/genesis4 built_in_10keV.in > genesis.log
