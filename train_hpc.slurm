#!/bin/bash
#SBATCH --job-name=fish_detection_training
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=logs/training_%j.out
#SBATCH --error=logs/training_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=your_email@hull.ac.uk

# MSc Dissertation: Fishing Activity Monitoring
# HPC Training Script for Viper Cluster
# Author: [Your Name]
# Date: 2024

echo "=========================================="
echo "Fish Detection Model Training on HPC"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_JOB_NODELIST"
echo "Start Time: $(date)"
echo "=========================================="

# Load required modules
module purge
module load cuda/11.8.0
module load cudnn/8.6.0
module load python/3.9.12
module load gcc/11.2.0

# Activate virtual environment
source ~/fishing_detection/venv/bin/activate

# Set environment variables
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
export TORCH_HOME=~/fishing_detection/.cache/torch
export WANDB_DIR=~/fishing_detection/wandb
export WANDB_PROJECT=fish-detection-hpc

# Navigate to project directory
cd ~/fishing_detection

# Parse command line arguments
MODEL_TYPE=${1:-yolov8}
MODE=${2:-detection}
CONFIG_FILE=${3:-config.yaml}

echo "Training Configuration:"
echo "  Model: $MODEL_TYPE"
echo "  Mode: $MODE"
echo "  Config: $CONFIG_FILE"
echo "=========================================="

# Check GPU availability
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU count: {torch.cuda.device_count()}'); print(f'GPU name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}')"

# Run training script with error handling
python training_script.py \
    --config $CONFIG_FILE \
    --model $MODEL_TYPE \
    --mode $MODE \
    --data_dir /scratch/$USER/fishnet_data \
    --experiment_name "${MODEL_TYPE}_${MODE}_$(date +%Y%m%d_%H%M%S)" \
    || { echo "Training failed with exit code $?"; exit 1; }

# Copy results to home directory (scratch is temporary)
echo "Copying results to permanent storage..."
cp -r checkpoints/* ~/fishing_detection/checkpoints/
cp -r runs/* ~/fishing_detection/runs/

echo "=========================================="
echo "Training completed successfully"
echo "End Time: $(date)"
echo "=========================================="

# Clean up scratch directory
rm -rf /scratch/$USER/temp_*
