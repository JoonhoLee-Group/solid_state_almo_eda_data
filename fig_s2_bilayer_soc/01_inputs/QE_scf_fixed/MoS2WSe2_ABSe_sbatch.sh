#!/bin/bash
#SBATCH --ntasks=128   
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
pwx="/u/pjrobins/software/qe-7.3.1/bin/pw.x"


JOBSCRATCH=${SCRATCH}/slurm_${SLURM_JOB_ID}_scratch
PREFIX="${SLURM_JOB_NAME}_${SLURM_JOB_ID}"

echo $SCRATCH
echo $JOBSCRATCH
echo $PREFIX

mkdir $JOBSCRATCH

echo "made scratch dir"

cat > pw_${SLURM_JOB_NAME}.in <<EOF
&CONTROL
   calculation      = 'scf'
   outdir      = '$JOBSCRATCH/',
   prefix      = '$PREFIX',
   restart_mode     = 'from_scratch'
   pseudo_dir       = '/u/pjrobins/begf_project/pseudofromQE'
/
&SYSTEM
  occupations = 'smearing',
  smearing    = 'gaussian',
  degauss     =  0.005,
  vdw_corr    = 'grimme-d3',
  ibrav = 4,
  space_group = 0,
  celldm(1) = 6.09326163073,
  celldm(3) = 9.3040127351,
  nspin = 1,
  nat = 6,
  ntyp = 4,
  nbnd = 50, 
  ecutwfc = 120.0,
/
&ELECTRONS
   conv_thr = 1e-10
   electron_maxstep = 1000
   mixing_beta = 0.1
   mixing_mode = 'local-TF'
   mixing_ndim = 12
   diagonalization = 'david'
   startingpot = 'atomic'
   startingwfc = 'atomic+random'
/
&IONS
/
&CELL
    cell_dofree   = 'ibrav+2Dxy'
/
ATOMIC_SPECIES
Mo 95.95  Mo.pbe-spn-kjpaw_psl.1.0.0.UPF
S  32.059  S.pbe-n-kjpaw_psl.1.0.0.UPF
W 183.84   W.pbe-spn-kjpaw_psl.1.0.0.UPF
Se 78.971 Se.pbe-dn-kjpaw_psl.1.0.0.UPF


ATOMIC_POSITIONS crystal
Mo               0.3333333333        0.6666666667        0.3887537604
S                0.6666666667        0.3333333333        0.4402655280
S                0.6666666667        0.3333333333        0.3371348734
W                0.6666666667        0.3333333333        0.6030877509
Se               0.0000000000        0.0000000000        0.6601209566
Se              -0.0000000000       -0.0000000000        0.5461073952

K_POINTS automatic
12 12 1 0 0 0
EOF

srun $pwx -i pw_${SLURM_JOB_NAME}.in

echo Current time `date`
