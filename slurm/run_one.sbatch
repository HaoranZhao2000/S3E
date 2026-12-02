#!/usr/bin/env bash
#SBATCH --job-name=s3e-repro
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
# Slurm opens this path before the script can create directories.
# Keep the scheduler log in the submission directory for a clean first run.
#SBATCH --output=s3e-repro_%j.out

set -euo pipefail

ROOT="${ROOT:?set ROOT to the extracted artifact directory}"
MODEL="${MODEL:-qwen3vl_8b}"
DATASET="${DATASET:-sugarcrepe}"
MODE="${MODE:-smoke}"

mkdir -p "${ROOT}/logs/slurm"
cd "${ROOT}"
bash release_tools/run_pipeline.sh "${MODEL}" "${DATASET}" "${MODE}"
