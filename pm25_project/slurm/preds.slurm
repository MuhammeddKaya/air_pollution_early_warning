#!/bin/bash
# (v5) Seçili 8 iş için test tahminlerini (npz) kaydeder: corr özniteliği, tohum 0, 2 omurga × 4 UQ.
# Sonuçlar results_preds/ altına yazılır; mevcut results/ klasörüne DOKUNMAZ.
# pm25_project/ klasöründen gönderin:  sbatch slurm/preds.slurm
#SBATCH -p barbun
#SBATCH -C weka
#SBATCH -A muhammedkaya
#SBATCH -J pm25_preds
#SBATCH -o logs/preds_%A_%a.out
#SBATCH -N 1
#SBATCH -n 20
#SBATCH --time=1-00:00:00
#SBATCH --array=1-9

cd $SLURM_SUBMIT_DIR
eval "$(/arf/home/muhammedkaya/miniconda3/bin/conda shell.bash hook)"
conda activate dl-env

export PYTHONPATH=.
export OMP_NUM_THREADS=$SLURM_NTASKS
export MKL_NUM_THREADS=$SLURM_NTASKS

# 1 = naive taban; sonrası: 22 27 32 37 (lstm corr ens/mc/quant/conf) ve 62 67 72 77 (gru corr ...)
JOBS=(1 22 27 32 37 62 67 72 77)
JOB=${JOBS[$((SLURM_ARRAY_TASK_ID-1))]}
python -m pm25_early_warning.run_experiment --job $JOB --out results_preds --device cpu
