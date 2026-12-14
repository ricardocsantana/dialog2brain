#!/bin/bash
#SBATCH -A naiss2026-4-1188-gpu
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:20:00
#SBATCH -J corpus_stats
#SBATCH --output=logs/corpus_stats-%j.out
#SBATCH --error=logs/corpus_stats-%j.err
set -eo pipefail
cd /nobackup/proj/disk/naiss2025-22-767/personal/caldasr/dialog2brain-release
export PYTHONPATH=$PWD
/nobackup/proj/disk/naiss2025-22-767/personal/caldasr/envs/brainai/bin/python corpus_stats.py
