# 🐟 Fishing Activity Monitoring: Detection and Classification of Fish Species Using Deep Learning

## MSc Dissertation Project - University of Hull

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-11.8-green.svg)](https://developer.nvidia.com/cuda-toolkit)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## 📋 Table of Contents

1. [Project Overview](#project-overview)
2. [Key Features](#key-features)
3. [Installation](#installation)
4. [Project Structure](#project-structure)
5. [Dataset](#dataset)
6. [Models](#models)
7. [Training](#training)
8. [Evaluation](#evaluation)
9. [Deployment](#deployment)
10. [Results](#results)
11. [Citation](#citation)
12. [Contact](#contact)

## 🎯 Project Overview

This project implements a comprehensive two-stage deep learning pipeline for detecting and classifying fish species from underwater, drone, and vessel-mounted imagery. The system supports sustainable fisheries management by providing automated monitoring capabilities to combat Illegal, Unreported, and Unregulated (IUU) fishing.

### Research Objectives

1. **Model Selection and Benchmarking**: Compare YOLOv8, Faster R-CNN, and DETR for fish detection
2. **Species Classification**: Implement ResNet50 and EfficientNet-B0 for accurate species identification
3. **Robustness Testing**: Evaluate performance under various underwater conditions
4. **Deployment Feasibility**: Assess real-time inference capabilities on GPU and HPC systems

## ✨ Key Features

- **Two-Stage Pipeline**: Combines object detection with fine-grained classification
- **Multiple Detection Models**: YOLOv8, Faster R-CNN, DETR
- **Advanced Classification**: ResNet50, EfficientNet-B0 with progressive unfreezing
- **Underwater-Specific Augmentations**: Simulates murky water, low light, and distortions
- **HPC Support**: Optimized for University of Hull's Viper cluster
- **Interactive Deployment**: Streamlit web application for real-time inference
- **Comprehensive Evaluation**: COCO metrics, confusion matrices, performance benchmarking

## 🚀 Installation

### Prerequisites

- Python 3.9+
- CUDA 11.8+ (for GPU support)
- 32GB+ RAM recommended
- NVIDIA GPU with 8GB+ VRAM

### Step 1: Clone Repository

```bash
git clone https://github.com/yourusername/fishing-activity-monitoring.git
cd fishing-activity-monitoring
```

### Step 2: Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Install Detectron2 (for Faster R-CNN)

```bash
# For CUDA 11.8
pip install detectron2 -f https://dl.fbaipublicfiles.com/detectron2/wheels/cu118/torch2.0/index.html
```

### Step 5: Download FishNet Dataset

```bash
python scripts/download_dataset.py --output data/fishnet
```

## 📁 Project Structure

```
fishing_activity_monitoring/
│
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── config.yaml                        # Main configuration
├── setup.py                          # Package setup
│
├── data/                             # Dataset directory
│   ├── fishnet/
│   │   ├── images/
│   │   └── annotations/
│   └── processed/
│
├── src/                              # Source code
│   ├── data_pipeline.py              # Data loading and augmentation
│   ├── detection_models.py           # Detection model implementations
│   ├── classification_models.py      # Classification model implementations
│   ├── two_stage_pipeline.py         # Integrated pipeline
│   ├── training_script.py            # Training orchestration
│   └── evaluation_metrics.py         # Evaluation utilities
│
├── notebooks/                        # Jupyter notebooks
│   └── fish_detection_training.ipynb # Complete training notebook
│
├── deployment/
│   └── streamlit_app.py             # Web application
│
├── hpc/                              # HPC scripts
│   ├── train_hpc.slurm              # Training job script
│   └── benchmark_hpc.slurm          # Benchmarking script
│
├── models/                           # Saved models
│   └── checkpoints/
│
└── results/                          # Results and visualizations
    ├── figures/
    └── metrics/
```

## 📊 Dataset

### FishNet Open Images Database

- **Size**: 50,000+ annotated images
- **Species**: 100+ commercially and ecologically significant species
- **Sources**: Underwater cameras, drones, vessel-mounted systems
- **Format**: COCO-style annotations

### Data Splits

- Training: 70% (35,000 images)
- Validation: 15% (7,500 images)
- Testing: 15% (7,500 images)

## 🤖 Models

### Detection Models

| Model | Architecture | Input Size | FPS (V100) | mAP@50 |
|-------|-------------|------------|------------|---------|
| YOLOv8-S | CSPDarknet | 640×640 | 85 | 78.5% |
| Faster R-CNN | ResNet50-FPN | 800×800 | 15 | 81.2% |
| DETR | Transformer | 800×800 | 12 | 79.8% |

### Classification Models

| Model | Parameters | Input Size | Top-1 Acc | Top-5 Acc |
|-------|------------|------------|-----------|-----------|
| ResNet50 | 25.6M | 224×224 | 87.3% | 96.2% |
| EfficientNet-B0 | 5.3M | 224×224 | 88.1% | 96.8% |

## 🏋️ Training

### Quick Start

```bash
# Train YOLOv8 detector
python src/training_script.py \
    --config config.yaml \
    --model yolov8 \
    --mode detection \
    --data_dir data/fishnet

# Train EfficientNet classifier
python src/training_script.py \
    --config config.yaml \
    --model efficientnet_b0 \
    --mode classification \
    --data_dir data/fishnet
```

### Google Colab / Kaggle

Open `notebooks/fish_detection_training.ipynb` and follow the instructions.

### HPC Training (Viper Cluster)

```bash
# Submit training job
sbatch hpc/train_hpc.slurm yolov8 detection config.yaml

# Submit benchmark job
sbatch hpc/benchmark_hpc.slurm
```

### Training Configuration

Edit `config.yaml` to customize:
- Model hyperparameters
- Data augmentation strategies
- Training schedules
- Evaluation metrics

## 📈 Evaluation

### Running Evaluation

```bash
python src/evaluation_metrics.py \
    --model_path models/checkpoints/best_model.pth \
    --test_data data/fishnet/test \
    --output_dir results/
```

### Metrics

**Detection Metrics:**
- Mean Average Precision (mAP@50, mAP@75, mAP@50:95)
- Precision-Recall curves
- Per-class Average Precision

**Classification Metrics:**
- Top-1 and Top-5 accuracy
- Confusion matrix
- Per-species precision/recall/F1
- ROC curves and AUC

## 🌐 Deployment

### Streamlit Web Application

```bash
# Run locally
streamlit run deployment/streamlit_app.py

# Access at http://localhost:8501
```

### Docker Deployment

```bash
# Build image
docker build -t fish-detection .

# Run container
docker run -p 8501:8501 fish-detection
```

### API Deployment

```bash
# FastAPI backend
uvicorn deployment.api:app --reload --host 0.0.0.0 --port 8000
```

## 📊 Results

### Performance Summary

| Pipeline | Detection mAP | Classification Acc | FPS | Latency |
|----------|---------------|-------------------|-----|---------|
| YOLOv8 + EfficientNet | 78.5% | 88.1% | 42 | 24ms |
| YOLOv8 + ResNet50 | 78.5% | 87.3% | 38 | 26ms |
| Faster R-CNN + EfficientNet | 81.2% | 88.1% | 12 | 83ms |

### Visualizations

Results available in `results/figures/`:
- Species distribution plots
- Confusion matrices
- Training curves
- Detection examples

## 🔧 Advanced Features

### Mixed Precision Training

```python
# Enable in config.yaml
mixed_precision: true
```

### Distributed Training

```bash
# Multi-GPU training
torchrun --nproc_per_node=4 src/training_script.py --config config.yaml
```

### Hyperparameter Optimization

```bash
# Using Optuna
python scripts/hyperparameter_search.py --trials 100
```

## 📚 Documentation

Comprehensive documentation available at:
- [API Reference](docs/api_reference.md)
- [Training Guide](docs/training_guide.md)
- [Deployment Guide](docs/deployment_guide.md)

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Open a Pull Request

## 📄 Citation

If you use this work in your research, please cite:

```bibtex
@mastersthesis{yourname2024fishing,
  title={Fishing Activity Monitoring: Detection and Classification of Fish Species Using Deep Learning},
  author={Danish Khan Afridi},
  year={2025},
  school={University of Hull},
  type={MSc Dissertation}
}
```

## 📧 Contact

**Author:** [Danish Khan Afridi]  
**Email:** d.afridi-2024@hull.ac.uk  
**Institution:** University of Hull  
**Department:** Artificial Intelligence and Data Science  
**Supervisor:** [Alex Richings]  

## 🙏 Acknowledgments

- University of Hull for computational resources (Viper HPC cluster)
- FishNet Open Images Database contributors
- PyTorch and Ultralytics communities
- Thesis supervisor and committee members

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

**Note:** This project is part of an MSc dissertation at the University of Hull. The code and models are provided for academic and research purposes.
