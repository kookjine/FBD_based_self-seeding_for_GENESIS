#!/bin/bash 

#PBS -l select=1:ncpus=20:mpiprocs=20

#PBS -N genesis

#PBS -q workq

#PBS -r n 

#PBS -j oe 



cd $PBS_O_WORKDIR

/home4/pal/kmoon/anaconda3/envs/genesis4/bin/mpirun -hostfile $PBS_NODEFILE -n 20 /home4/pal/kmoon/anaconda3/envs/genesis4/bin/genesis4 HH_10keV.in > genesis.log

