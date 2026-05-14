#!/bin/bash
#SBATCH --ntasks=128   
#SBATCH --mem-per-cpu=1G  
#SBATCH --time=3:00:00      
#SBATCH --partition=cpu
#SBATCH --account=begf-delta-cpu
#SBATCH --constraint="scratch&projects"
#SBATCH --job-name=MoS2WSe2_BR
#SBATCH --output=MoS2WSe2_BR_%j.out
#SBATCH --error=MoS2WSe2_BR_%j.err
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
  celldm(1) = 6.09303473,
  celldm(3) = 9.304359200,
  nspin = 1,
  nat = 6,
  ntyp = 4,
  nbnd = 100, 
  ecutwfc = 120.0,
  noncolin = .true.
  lspinorb = .true.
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
Mo 95.95  Mo.rel-pbe-spn-kjpaw_psl.1.0.0.UPF
S  32.059  S.rel-pbe-n-kjpaw_psl.1.0.0.UPF
W 183.84   W.rel-pbe-spn-kjpaw_psl.1.0.0.UPF
Se 78.971 Se.rel-pbe-dn-kjpaw_psl.1.0.0.UPF


ATOMIC_POSITIONS crystal
Mo               0.6666666660        0.3333333330        0.3910489343  
S                0.3333333330        0.6666666660        0.4425764312  
S                0.3333333330        0.6666666660        0.3394351000  
W                0.1666666660        0.3333333330        0.6089610843  
Se               0.8333333330        0.6666666660        0.6660024718  
Se               0.8333333330        0.6666666660        0.5519750245  

K_POINTS automatic
12 12 1 0 0 0
EOF

srun $pwx -i pw_${SLURM_JOB_NAME}.in

echo Current time `date`

echo $SCRATCH
echo $JOBSCRATCH
echo $PREFIX


cat > pw_${SLURM_JOB_NAME}.in <<EOF
&CONTROL
   calculation      = 'bands'
   outdir      = '$JOBSCRATCH/',
   prefix      = '$PREFIX',
   pseudo_dir       = '/u/pjrobins/begf_project/pseudofromQE'
/
&SYSTEM
  occupations = 'smearing',
  smearing    = 'gaussian',
  degauss     =  0.005,
  vdw_corr    = 'grimme-d3',
  ibrav = 4,
  space_group = 0,
  celldm(1) = 6.09303473,
  celldm(3) = 9.304359200,
  nspin = 1,
  nat = 6,
  ntyp = 4,
  nbnd = 100, 
  ecutwfc = 120.0,
  noncolin = .true.
  lspinorb = .true.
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
/
ATOMIC_SPECIES
Mo 95.95  Mo.rel-pbe-spn-kjpaw_psl.1.0.0.UPF
S  32.059  S.rel-pbe-n-kjpaw_psl.1.0.0.UPF
W 183.84   W.rel-pbe-spn-kjpaw_psl.1.0.0.UPF
Se 78.971 Se.rel-pbe-dn-kjpaw_psl.1.0.0.UPF


ATOMIC_POSITIONS crystal
Mo               0.6666666660        0.3333333330        0.3910489343  
S                0.3333333330        0.6666666660        0.4425764312  
S                0.3333333330        0.6666666660        0.3394351000  
W                0.1666666660        0.3333333330        0.6089610843  
Se               0.8333333330        0.6666666660        0.6660024718  
Se               0.8333333330        0.6666666660        0.5519750245  

K_POINTS crystal_b
40
    0.00000000     0.00000000     0.00000000 1
    0.03571429     0.00000000     0.00000000 1
    0.07142857     0.00000000     0.00000000 1
    0.10714286     0.00000000     0.00000000 1
    0.14285714     0.00000000     0.00000000 1
    0.17857143     0.00000000     0.00000000 1
    0.21428571     0.00000000     0.00000000 1
    0.25000000     0.00000000     0.00000000 1
    0.28571429     0.00000000     0.00000000 1
    0.32142857     0.00000000     0.00000000 1
    0.35714286     0.00000000     0.00000000 1
    0.39285714     0.00000000     0.00000000 1
    0.42857143     0.00000000     0.00000000 1
    0.46428571     0.00000000     0.00000000 1
    0.50000000     0.00000000     0.00000000 1
    0.47916667     0.04166667     0.00000000 1
    0.45833333     0.08333333     0.00000000 1
    0.43750000     0.12500000     0.00000000 1
    0.41666667     0.16666667     0.00000000 1
    0.39583333     0.20833333     0.00000000 1
    0.37500000     0.25000000     0.00000000 1
    0.35416667     0.29166667     0.00000000 1
    0.33333333     0.33333333     0.00000000 1
    0.31372549     0.31372549     0.00000000 1
    0.29411765     0.29411765     0.00000000 1
    0.27450980     0.27450980     0.00000000 1
    0.25490196     0.25490196     0.00000000 1
    0.23529412     0.23529412     0.00000000 1
    0.21568627     0.21568627     0.00000000 1
    0.19607843     0.19607843     0.00000000 1
    0.17647059     0.17647059     0.00000000 1
    0.15686275     0.15686275     0.00000000 1
    0.13725490     0.13725490     0.00000000 1
    0.11764706     0.11764706     0.00000000 1
    0.09803922     0.09803922     0.00000000 1
    0.07843137     0.07843137     0.00000000 1
    0.05882353     0.05882353     0.00000000 1
    0.03921569     0.03921569     0.00000000 1
    0.01960784     0.01960784     0.00000000 1
    0.00000000     0.00000000     0.00000000 1
EOF

srun $pwx -i pw_${SLURM_JOB_NAME}.in

echo Current time `date`

bandsx="/u/pjrobins/software/qe-7.3.1/bin/bands.x"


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
