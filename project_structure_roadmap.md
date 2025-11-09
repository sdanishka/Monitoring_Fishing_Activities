# Fishing Activity Monitoring: Project Structure and Implementation Roadmap

## Project Directory Structure

```
fishing_activity_monitoring/
│
├── README.md                          # Project overview and setup instructions
├── requirements.txt                    # Python dependencies
├── environment.yml                     # Conda environment specification
├── .gitignore                         # Git ignore file
│
├── config/
│   ├── config.yaml                   # Main configuration file
│   ├── model_configs/
│   │   ├── yolov8_config.yaml        # YOLOv8 specific parameters
│   │   ├── faster_rcnn_config.yaml   # Faster R-CNN parameters
│   │   ├── detr_config.yaml          # DETR parameters
│   │   ├── resnet50_config.yaml      # ResNet50 classifier config
│   │   └── efficientnet_config.yaml  # EfficientNet-B0 config
│   └── hpc_config.yaml               # HPC cluster configuration
│
├── data/
│   ├── raw/                          # Original FishNet dataset
│   ├── processed/                    # Preprocessed images
│   ├── augmented/                    # Augmented training data
│   ├── annotations/                  # Bounding box annotations
│   └── splits/                       # Train/val/test splits
│
├── notebooks/
│   ├── 01_data_exploration.ipynb     # Initial data analysis
│   ├── 02_data_preprocessing.ipynb   # Data preparation pipeline
│   ├── 03_yolov8_training.ipynb      # YOLOv8 training (Colab)
│   ├── 04_faster_rcnn_training.ipynb # Faster R-CNN training (Colab)
│   ├── 05_detr_training.ipynb        # DETR training (Colab)
│   ├── 06_resnet50_training.ipynb    # ResNet50 classifier (Kaggle)
│   ├── 07_efficientnet_training.ipynb # EfficientNet-B0 (Kaggle)
│   ├── 08_model_evaluation.ipynb     # Comparative analysis
│   └── 09_hpc_benchmarking.ipynb     # HPC performance tests
│
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py               # FishNet dataset loader
│   │   ├── augmentation.py          # Data augmentation pipeline
│   │   ├── preprocessing.py         # Image preprocessing utilities
│   │   └── annotation_tools.py      # Annotation format converters
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── detection/
│   │   │   ├── yolo.py             # YOLOv8 implementation
│   │   │   ├── faster_rcnn.py      # Faster R-CNN implementation
│   │   │   └── detr.py             # DETR implementation
│   │   ├── classification/
│   │   │   ├── resnet.py           # ResNet50 classifier
│   │   │   └── efficientnet.py     # EfficientNet-B0 classifier
│   │   └── ensemble.py              # Two-stage pipeline integration
│   │
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py               # Base trainer class
│   │   ├── detection_trainer.py     # Detection model training
│   │   ├── classification_trainer.py # Classification training
│   │   └── callbacks.py             # Training callbacks
│   │
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py               # mAP, FPS, accuracy metrics
│   │   ├── visualization.py         # Result visualization tools
│   │   └── benchmarking.py          # Performance benchmarking
│   │
│   └── utils/
│       ├── __init__.py
│       ├── logger.py                # Logging utilities
│       ├── checkpoint.py            # Model checkpointing
│       └── device.py                # GPU/HPC device management
│
├── deployment/
│   ├── streamlit_app.py             # Main Streamlit application
│   ├── app_utils.py                 # Application utilities
│   ├── static/                      # Static assets for web app
│   └── Dockerfile                   # Docker containerization
│
├── hpc/
│   ├── viper_setup.sh               # HPC environment setup script
│   ├── job_scripts/
│   │   ├── training_job.slurm       # SLURM training job script
│   │   └── inference_job.slurm      # SLURM inference job script
│   └── benchmarks/                  # HPC benchmark results
│
├── experiments/
│   ├── experiment_logs/             # Training logs
│   ├── model_weights/               # Saved model checkpoints
│   └── results/                     # Evaluation results
│
├── dissertation/
│   ├── thesis.docx                  # Main dissertation document
│   ├── figures/                     # Thesis figures and diagrams
│   ├── tables/                      # Results tables
│   └── references.bib               # Bibliography file
│
└── tests/
    ├── test_data_pipeline.py        # Data pipeline tests
    ├── test_models.py                # Model unit tests
    └── test_metrics.py               # Metrics validation tests
```

## Implementation Phases

### Phase 1: Environment Setup and Data Preparation (Week 1-2)

#### 1.1 Development Environment Configuration
- Set up Google Colab notebooks with GPU runtime
- Configure Kaggle notebooks for classification training
- Prepare local development environment with CUDA support
- Initialize HPC access credentials for Viper cluster

#### 1.2 Dataset Acquisition and Analysis
- Download FishNet Open Images Database
- Perform exploratory data analysis:
  - Species distribution analysis
  - Image quality assessment
  - Annotation completeness verification
  - Class imbalance identification

#### 1.3 Data Pipeline Implementation
- Implement custom PyTorch Dataset classes
- Create annotation format converters (COCO, YOLO, Pascal VOC)
- Develop preprocessing pipeline:
  - Image resizing and normalization
  - Bounding box coordinate transformation
  - Data validation utilities

### Phase 2: Detection Model Development (Week 3-5)

#### 2.1 YOLOv8 Implementation
- Utilize Ultralytics YOLOv8 framework
- Configure model architecture (YOLOv8n, YOLOv8s, YOLOv8m)
- Implement custom loss functions if needed
- Training hyperparameters:
  - Learning rate: 0.01 with cosine annealing
  - Batch size: 16 (adjust based on GPU memory)
  - Epochs: 100 with early stopping
  - Augmentation: Mosaic, MixUp, HSV adjustment

#### 2.2 Faster R-CNN Implementation
- Use Detectron2 or torchvision implementation
- Backbone selection (ResNet50-FPN, ResNet101-FPN)
- Region Proposal Network (RPN) configuration
- Training parameters:
  - Base learning rate: 0.001
  - ROI batch size: 512
  - Anchor scales: [32, 64, 128, 256, 512]

#### 2.3 DETR Implementation
- Implement using Facebook's DETR repository
- Configure transformer architecture
- Set detection head parameters
- Training configuration:
  - Learning rate: 1e-4 for transformer, 1e-5 for backbone
  - Number of queries: 100
  - Auxiliary loss weight: 0.4

### Phase 3: Classification Model Development (Week 4-6)

#### 3.1 ResNet50 Classifier
- Initialize with ImageNet pretrained weights
- Modify final fully connected layer for fish species
- Implement fine-tuning strategy:
  - Freeze early layers initially
  - Progressive unfreezing
  - Learning rate: 0.001 with step decay

#### 3.2 EfficientNet-B0 Classifier
- Use timm library implementation
- Apply compound scaling methodology
- Training strategy:
  - Mixed precision training
  - Label smoothing (α=0.1)
  - Stochastic depth regularization

### Phase 4: Two-Stage Pipeline Integration (Week 6-7)

#### 4.1 Pipeline Architecture
```python
class TwoStagePipeline:
    def __init__(self, detector, classifier):
        self.detector = detector
        self.classifier = classifier
        self.confidence_threshold = 0.5
        self.nms_threshold = 0.4
    
    def process_image(self, image):
        # Stage 1: Detection
        detections = self.detector.predict(image)
        filtered_boxes = self.apply_nms(detections)
        
        # Stage 2: Classification
        predictions = []
        for box in filtered_boxes:
            crop = self.extract_crop(image, box)
            species = self.classifier.predict(crop)
            predictions.append({
                'bbox': box,
                'species': species,
                'confidence': species['confidence']
            })
        
        return predictions
```

#### 4.2 Optimization Strategies
- Batch processing for multiple detections
- GPU memory management
- Inference optimization techniques

### Phase 5: Evaluation and Benchmarking (Week 7-8)

#### 5.1 Metrics Implementation
- Detection metrics:
  - Mean Average Precision (mAP@0.5, mAP@0.5:0.95)
  - Precision-Recall curves
  - F1 scores per class
- Classification metrics:
  - Top-1 and Top-5 accuracy
  - Confusion matrix
  - Per-species precision/recall
- System metrics:
  - Frames per second (FPS)
  - Latency (ms)
  - Memory consumption (GB)

#### 5.2 Comparative Analysis Framework
```python
def benchmark_models(models, test_dataset):
    results = {}
    for model_name, model in models.items():
        results[model_name] = {
            'mAP': calculate_map(model, test_dataset),
            'fps': measure_fps(model, test_dataset),
            'latency': measure_latency(model),
            'memory': profile_memory(model)
        }
    return results
```

### Phase 6: HPC Deployment and Testing (Week 8-9)

#### 6.1 Viper Cluster Configuration
```bash
#!/bin/bash
#SBATCH --job-name=fish_detection
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --mem=32G

module load cuda/11.8
module load python/3.9
source activate fish_detection

python train_detection.py --config config/hpc_config.yaml
```

#### 6.2 Performance Comparison
- Local GPU vs HPC benchmarking
- Multi-GPU scaling analysis
- Resource utilization profiling

### Phase 7: Streamlit Application Development (Week 9-10)

#### 7.1 Application Architecture
```python
import streamlit as st
import torch
from PIL import Image

class FishDetectionApp:
    def __init__(self):
        self.load_models()
    
    def main(self):
        st.title("Fish Species Detection and Classification")
        
        # File upload
        uploaded_file = st.file_uploader("Choose an image...", 
                                        type=["jpg", "png", "jpeg"])
        
        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, caption='Uploaded Image')
            
            if st.button('Analyze'):
                with st.spinner('Processing...'):
                    results = self.process_image(image)
                    self.display_results(results)
```

#### 7.2 Deployment Features
- Real-time inference visualization
- Confidence score thresholding
- Species information display
- Performance metrics dashboard

### Phase 8: Dissertation Writing (Week 10-12)

#### 8.1 Document Structure
1. **Abstract** (250 words)
2. **Introduction** (2,500 words)
   - Background on IUU fishing
   - Computer vision in fisheries
   - Research objectives and contributions
3. **Literature Review** (3,500 words)
   - Object detection architectures
   - Fish species classification methods
   - Dataset challenges
4. **Methodology** (4,000 words)
   - Dataset description
   - Model architectures
   - Training procedures
   - Evaluation framework
5. **Results and Analysis** (4,000 words)
   - Quantitative results
   - Comparative analysis
   - HPC benchmarking
6. **Discussion** (2,500 words)
   - Performance analysis
   - Practical implications
   - Limitations
7. **Conclusion** (1,500 words)
   - Key findings
   - Future work
8. **References** (APA format)

## Critical Success Factors

### Technical Considerations
1. **GPU Memory Management**: Optimize batch sizes for available VRAM
2. **Data Augmentation Balance**: Avoid overfitting while maintaining realism
3. **Hyperparameter Tuning**: Use Optuna or Ray Tune for systematic optimization
4. **Model Versioning**: Track experiments with MLflow or Weights & Biases

### Research Quality Assurance
1. **Reproducibility**: Set random seeds, document all parameters
2. **Statistical Significance**: Use appropriate statistical tests for comparisons
3. **Ablation Studies**: Validate design choices systematically
4. **Cross-validation**: Implement k-fold validation for robust results

### Risk Mitigation Strategies
1. **Data Quality Issues**: Implement robust preprocessing and validation
2. **Training Instability**: Use gradient clipping and learning rate scheduling
3. **HPC Access Limitations**: Prepare fallback options with cloud providers
4. **Time Management**: Build buffer time for each phase

## Deliverables Checklist

- [ ] Trained detection models (YOLOv8, Faster R-CNN, DETR)
- [ ] Trained classification models (ResNet50, EfficientNet-B0)
- [ ] Integrated two-stage pipeline
- [ ] Streamlit deployment application
- [ ] HPC benchmarking results
- [ ] Comprehensive evaluation metrics
- [ ] Source code repository
- [ ] Model weights and checkpoints
- [ ] Dissertation document (18,000 words)
- [ ] Presentation slides
