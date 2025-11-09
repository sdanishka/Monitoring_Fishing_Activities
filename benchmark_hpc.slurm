#!/bin/bash
#SBATCH --job-name=fish_detection_benchmark
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/benchmark_%j.out
#SBATCH --error=logs/benchmark_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=your_email@hull.ac.uk

# MSc Dissertation: Fishing Activity Monitoring
# HPC Benchmarking Script for Model Performance Comparison
# Author: [Your Name]
# Date: 2024

echo "=========================================="
echo "Fish Detection Model Benchmarking on HPC"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_JOB_NODELIST"
echo "GPUs allocated: $SLURM_GPUS"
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

# Navigate to project directory
cd ~/fishing_detection

# Create results directory
RESULTS_DIR="benchmark_results/$(date +%Y%m%d_%H%M%S)"
mkdir -p $RESULTS_DIR

# Python benchmarking script
cat << 'EOF' > benchmark.py
"""
HPC Benchmarking Script for Fish Detection Models
"""

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
import time
import json
import numpy as np
from pathlib import Path
import psutil
import GPUtil
from typing import Dict, List
import argparse
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class HPCBenchmark:
    """Comprehensive benchmarking for HPC deployment"""
    
    def __init__(self, results_dir: str):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(exist_ok=True, parents=True)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # System info
        self.system_info = self._get_system_info()
        
    def _get_system_info(self) -> Dict:
        """Collect system information"""
        info = {
            'cpu_count': psutil.cpu_count(),
            'cpu_freq': psutil.cpu_freq().current if psutil.cpu_freq() else None,
            'memory_total_gb': psutil.virtual_memory().total / (1024**3),
            'cuda_available': torch.cuda.is_available(),
            'cuda_version': torch.version.cuda if torch.cuda.is_available() else None,
            'gpu_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
            'gpus': []
        }
        
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                gpu_info = {
                    'index': i,
                    'name': torch.cuda.get_device_name(i),
                    'memory_total_gb': torch.cuda.get_device_properties(i).total_memory / (1024**3)
                }
                info['gpus'].append(gpu_info)
        
        return info
    
    def benchmark_model_loading(self, model_paths: Dict[str, str]) -> Dict:
        """Benchmark model loading times"""
        results = {}
        
        for model_name, model_path in model_paths.items():
            start_time = time.time()
            
            # Load model
            checkpoint = torch.load(model_path, map_location=self.device)
            
            load_time = time.time() - start_time
            
            # Get model size
            model_size_mb = Path(model_path).stat().st_size / (1024**2)
            
            results[model_name] = {
                'load_time_s': load_time,
                'model_size_mb': model_size_mb
            }
            
            logger.info(f"{model_name}: Load time={load_time:.2f}s, Size={model_size_mb:.1f}MB")
        
        return results
    
    def benchmark_inference(
        self,
        model,
        input_sizes: List[tuple],
        batch_sizes: List[int],
        num_iterations: int = 100
    ) -> Dict:
        """Benchmark inference performance"""
        model.eval()
        model.to(self.device)
        
        results = {}
        
        for input_size in input_sizes:
            for batch_size in batch_sizes:
                key = f"input_{input_size}_batch_{batch_size}"
                
                # Create dummy input
                dummy_input = torch.randn(batch_size, 3, *input_size).to(self.device)
                
                # Warmup
                for _ in range(10):
                    with torch.no_grad():
                        _ = model(dummy_input)
                
                # Benchmark
                torch.cuda.synchronize()
                latencies = []
                
                for _ in range(num_iterations):
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    
                    with torch.no_grad():
                        _ = model(dummy_input)
                    
                    torch.cuda.synchronize()
                    end = time.perf_counter()
                    
                    latencies.append((end - start) * 1000)  # ms
                
                # Memory usage
                memory_allocated = torch.cuda.memory_allocated() / (1024**2)  # MB
                memory_reserved = torch.cuda.memory_reserved() / (1024**2)  # MB
                
                results[key] = {
                    'mean_latency_ms': np.mean(latencies),
                    'std_latency_ms': np.std(latencies),
                    'min_latency_ms': np.min(latencies),
                    'max_latency_ms': np.max(latencies),
                    'p50_latency_ms': np.percentile(latencies, 50),
                    'p95_latency_ms': np.percentile(latencies, 95),
                    'p99_latency_ms': np.percentile(latencies, 99),
                    'throughput_fps': 1000 / np.mean(latencies) * batch_size,
                    'memory_allocated_mb': memory_allocated,
                    'memory_reserved_mb': memory_reserved
                }
                
                logger.info(f"{key}: Latency={np.mean(latencies):.2f}ms, FPS={results[key]['throughput_fps']:.1f}")
        
        return results
    
    def benchmark_data_pipeline(
        self,
        dataloader,
        num_batches: int = 100
    ) -> Dict:
        """Benchmark data loading pipeline"""
        load_times = []
        
        for i, batch in enumerate(dataloader):
            if i >= num_batches:
                break
            
            start = time.perf_counter()
            # Simulate moving to GPU
            if isinstance(batch, (list, tuple)):
                for item in batch:
                    if isinstance(item, torch.Tensor):
                        item.to(self.device, non_blocking=True)
            end = time.perf_counter()
            
            load_times.append((end - start) * 1000)
        
        results = {
            'mean_load_time_ms': np.mean(load_times),
            'std_load_time_ms': np.std(load_times),
            'min_load_time_ms': np.min(load_times),
            'max_load_time_ms': np.max(load_times),
            'data_throughput': len(dataloader.dataset) / sum(load_times) * 1000
        }
        
        return results
    
    def benchmark_multi_gpu(self, model, world_size: int) -> Dict:
        """Benchmark multi-GPU training"""
        # This would use DistributedDataParallel
        # Simplified version for demonstration
        
        results = {}
        
        if torch.cuda.device_count() >= world_size:
            # Setup would go here
            results['gpu_count'] = world_size
            results['theoretical_speedup'] = world_size
            # Actual implementation would measure real speedup
            
        return results
    
    def save_results(self, all_results: Dict):
        """Save benchmark results"""
        # Add system info
        all_results['system_info'] = self.system_info
        all_results['timestamp'] = time.strftime('%Y-%m-%d %H:%M:%S')
        
        # Save as JSON
        with open(self.results_dir / 'benchmark_results.json', 'w') as f:
            json.dump(all_results, f, indent=2, default=str)
        
        # Save summary
        self._create_summary_report(all_results)
    
    def _create_summary_report(self, results: Dict):
        """Create human-readable summary report"""
        report = []
        report.append("=" * 80)
        report.append("HPC BENCHMARK REPORT")
        report.append("=" * 80)
        report.append(f"Timestamp: {results['timestamp']}")
        report.append(f"GPU Count: {results['system_info']['gpu_count']}")
        
        if results['system_info']['gpus']:
            report.append("\nGPU Information:")
            for gpu in results['system_info']['gpus']:
                report.append(f"  - {gpu['name']} ({gpu['memory_total_gb']:.1f} GB)")
        
        report.append("\n" + "=" * 80)
        
        # Add benchmark results
        for key, value in results.items():
            if key not in ['system_info', 'timestamp']:
                report.append(f"\n{key}:")
                if isinstance(value, dict):
                    for k, v in value.items():
                        if isinstance(v, float):
                            report.append(f"  {k}: {v:.3f}")
                        else:
                            report.append(f"  {k}: {v}")
        
        report.append("\n" + "=" * 80)
        
        # Save report
        with open(self.results_dir / 'benchmark_report.txt', 'w') as f:
            f.write('\n'.join(report))

def main():
    parser = argparse.ArgumentParser(description='HPC Benchmarking')
    parser.add_argument('--results_dir', type=str, required=True)
    parser.add_argument('--model_dir', type=str, default='./models')
    args = parser.parse_args()
    
    # Initialize benchmark
    benchmark = HPCBenchmark(args.results_dir)
    
    # Import models
    from detection_models import create_detector
    from classification_models import create_classifier
    from data_pipeline import FishNetDataModule
    
    logger.info("Starting HPC benchmarking...")
    
    all_results = {}
    
    # 1. Model loading benchmark
    model_paths = {
        'yolov8': f"{args.model_dir}/yolov8_best.pth",
        'faster_rcnn': f"{args.model_dir}/faster_rcnn_best.pth",
        'resnet50': f"{args.model_dir}/resnet50_best.pth",
        'efficientnet': f"{args.model_dir}/efficientnet_best.pth"
    }
    
    # Filter existing models
    model_paths = {k: v for k, v in model_paths.items() if Path(v).exists()}
    
    if model_paths:
        logger.info("Benchmarking model loading...")
        all_results['model_loading'] = benchmark.benchmark_model_loading(model_paths)
    
    # 2. Inference benchmark for detection models
    logger.info("Benchmarking detection models...")
    detection_results = {}
    
    for model_name in ['yolov8']:
        try:
            config = {'model_size': 's', 'num_classes': 100}
            model = create_detector(model_name, config)
            
            results = benchmark.benchmark_inference(
                model.model,
                input_sizes=[(640, 640), (1280, 720), (1920, 1080)],
                batch_sizes=[1, 4, 8, 16],
                num_iterations=50
            )
            detection_results[model_name] = results
        except Exception as e:
            logger.error(f"Failed to benchmark {model_name}: {e}")
    
    all_results['detection_inference'] = detection_results
    
    # 3. Inference benchmark for classification models
    logger.info("Benchmarking classification models...")
    classification_results = {}
    
    for model_name in ['resnet50', 'efficientnet_b0']:
        try:
            config = {'num_classes': 100, 'pretrained': True}
            model = create_classifier(model_name, config)
            
            results = benchmark.benchmark_inference(
                model.model,
                input_sizes=[(224, 224)],
                batch_sizes=[1, 8, 16, 32],
                num_iterations=100
            )
            classification_results[model_name] = results
        except Exception as e:
            logger.error(f"Failed to benchmark {model_name}: {e}")
    
    all_results['classification_inference'] = classification_results
    
    # 4. Data pipeline benchmark
    logger.info("Benchmarking data pipeline...")
    try:
        data_module = FishNetDataModule(
            data_dir="/scratch/fishnet_data/images",
            annotations_dir="/scratch/fishnet_data/annotations",
            batch_size=16,
            num_workers=8,
            mode='detection'
        )
        
        dataloader = data_module.train_dataloader()
        all_results['data_pipeline'] = benchmark.benchmark_data_pipeline(dataloader, num_batches=50)
    except Exception as e:
        logger.error(f"Failed to benchmark data pipeline: {e}")
    
    # 5. Multi-GPU benchmark (if available)
    if torch.cuda.device_count() > 1:
        logger.info("Benchmarking multi-GPU setup...")
        model = create_detector('yolov8', {'model_size': 's', 'num_classes': 100})
        all_results['multi_gpu'] = benchmark.benchmark_multi_gpu(
            model.model,
            world_size=torch.cuda.device_count()
        )
    
    # Save results
    benchmark.save_results(all_results)
    logger.info(f"Results saved to {args.results_dir}")
    
    # Print summary
    print("\n" + "=" * 80)
    print("BENCHMARK SUMMARY")
    print("=" * 80)
    print(f"GPU Count: {torch.cuda.device_count()}")
    print(f"Results saved to: {args.results_dir}")
    
    if 'detection_inference' in all_results:
        print("\nDetection Models (640x640, batch=8):")
        for model_name, results in all_results['detection_inference'].items():
            key = 'input_(640, 640)_batch_8'
            if key in results:
                print(f"  {model_name}: {results[key]['mean_latency_ms']:.1f}ms, "
                      f"{results[key]['throughput_fps']:.1f} FPS")
    
    if 'classification_inference' in all_results:
        print("\nClassification Models (224x224, batch=32):")
        for model_name, results in all_results['classification_inference'].items():
            key = 'input_(224, 224)_batch_32'
            if key in results:
                print(f"  {model_name}: {results[key]['mean_latency_ms']:.1f}ms, "
                      f"{results[key]['throughput_fps']:.1f} FPS")
    
    print("=" * 80)

if __name__ == "__main__":
    main()
EOF

# Run benchmarking
echo "Running benchmarking script..."
python benchmark.py --results_dir $RESULTS_DIR --model_dir ~/fishing_detection/models

# GPU comparison benchmark
echo "=========================================="
echo "Running GPU comparison benchmark..."
echo "=========================================="

# Single GPU benchmark
export CUDA_VISIBLE_DEVICES=0
python benchmark.py --results_dir $RESULTS_DIR/single_gpu --model_dir ~/fishing_detection/models

# Multi-GPU benchmark (if available)
if [ $SLURM_GPUS -gt 1 ]; then
    export CUDA_VISIBLE_DEVICES=0,1,2,3
    python benchmark.py --results_dir $RESULTS_DIR/multi_gpu --model_dir ~/fishing_detection/models
fi

# CPU benchmark for comparison
echo "=========================================="
echo "Running CPU benchmark for comparison..."
echo "=========================================="
export CUDA_VISIBLE_DEVICES=""
python benchmark.py --results_dir $RESULTS_DIR/cpu --model_dir ~/fishing_detection/models

# Aggregate results
python -c "
import json
import pandas as pd
from pathlib import Path

results_dir = Path('$RESULTS_DIR')
all_results = {}

for subdir in results_dir.iterdir():
    if subdir.is_dir():
        json_file = subdir / 'benchmark_results.json'
        if json_file.exists():
            with open(json_file) as f:
                all_results[subdir.name] = json.load(f)

# Create comparison summary
summary = pd.DataFrame()
for config_name, results in all_results.items():
    if 'detection_inference' in results:
        for model_name, model_results in results['detection_inference'].items():
            for key, metrics in model_results.items():
                row = {
                    'configuration': config_name,
                    'model': model_name,
                    'input_config': key,
                    'mean_latency_ms': metrics['mean_latency_ms'],
                    'throughput_fps': metrics['throughput_fps'],
                    'memory_mb': metrics.get('memory_allocated_mb', 0)
                }
                summary = pd.concat([summary, pd.DataFrame([row])], ignore_index=True)

# Save summary
summary.to_csv(results_dir / 'benchmark_summary.csv', index=False)
print('Benchmark Summary:')
print(summary.to_string())
"

# Copy results to permanent storage
cp -r $RESULTS_DIR ~/fishing_detection/benchmark_results/

echo "=========================================="
echo "Benchmarking completed successfully"
echo "Results saved to: $RESULTS_DIR"
echo "End Time: $(date)"
echo "=========================================="
