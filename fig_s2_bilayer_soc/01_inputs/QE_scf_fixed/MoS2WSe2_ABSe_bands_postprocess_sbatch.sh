#!/bin/bash
#SBATCH --ntasks=12   
#SBATCH --mem-per-cpu=1G  
#SBATCH --time=1:00:00      
#SBATCH --partition=cpu
#SBATCH --account=begf-delta-cpu
#SBATCH --constraint="scratch&projects"
#SBATCH --job-name=MoS2WSe2_ABSe
#SBATCH --output=MoS2WSe2_ABSe_%j.out
#SBATCH --error=MoS2WSe2_ABSe_%j.err
#SBATCH --mail-user=pjrobinson@fas.harvard.edu
#SBATCH --mail-type="BEGIN,END"
#
# This script written on Mon Feb  9 18:42:52 EST 2026

echo Current time `date`

# Setup enviroment and scratch directories
module reset
module load intel-oneapi-mkl/2024.2.2
module list
bandsx="/u/pjrobins/software/qe-7.3.1/bin/bands.x"

readjobID=17029695
JOBSCRATCH=${SCRATCH}/slurm_${readjobID}_scratch
PREFIX="${SLURM_JOB_NAME}_${readjobID}"

echo $SCRATCH
echo $JOBSCRATCH
echo $PREFIX


cat > bands_${SLURM_JOB_NAME}.in <<EOF
&BANDS
    outdir='$JOBSCRATCH/'
    prefix='$PREFIX'
    filband='${PREFIX}_bands.dat'
/
EOF

srun $bandsx -i bands_${SLURM_JOB_NAME}.in

echo Current time `date`
