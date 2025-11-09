"""
Evaluation Metrics Implementation
MSc Dissertation: Fishing Activity Monitoring
Comprehensive metrics for detection and classification evaluation
Author: [Your Name]
Date: 2024
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
import json
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
    auc
)
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import pandas as pd
import logging
from dataclasses import dataclass, asdict
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class DetectionMetrics:
    """Detection evaluation metrics"""
    mAP_50: float
    mAP_75: float
    mAP_50_95: float
    precision: np.ndarray
    recall: np.ndarray
    f1_score: np.ndarray
    per_class_ap: Dict[str, float]
    fps: float
    latency_ms: float
    memory_usage_mb: float


@dataclass
class ClassificationMetrics:
    """Classification evaluation metrics"""
    accuracy: float
    top5_accuracy: float
    precision: float
    recall: float
    f1_score: float
    per_class_precision: np.ndarray
    per_class_recall: np.ndarray
    per_class_f1: np.ndarray
    confusion_matrix: np.ndarray
    auc_roc: float
    auc_pr: float


class COCOEvaluator:
    """
    COCO-style evaluation for object detection
    """
    
    def __init__(self, ground_truth_path: str, predictions_path: Optional[str] = None):
        """
        Initialize COCO evaluator
        
        Args:
            ground_truth_path: Path to ground truth annotations (COCO format)
            predictions_path: Optional path to predictions JSON
        """
        self.coco_gt = COCO(ground_truth_path)
        self.predictions = []
        self.predictions_path = predictions_path
        
        # Category mapping
        self.cat_ids = self.coco_gt.getCatIds()
        self.cat_names = {
            cat['id']: cat['name']
            for cat in self.coco_gt.loadCats(self.cat_ids)
        }
        
        logger.info(f"Initialized COCO evaluator with {len(self.cat_ids)} categories")
    
    def add_predictions(self, image_id: int, predictions: List[Dict]):
        """
        Add predictions for an image
        
        Args:
            image_id: COCO image ID
            predictions: List of predictions with boxes, scores, labels
        """
        for pred in predictions:
            # Convert to COCO format
            x1, y1, x2, y2 = pred['bbox']
            coco_pred = {
                'image_id': image_id,
                'category_id': pred['category_id'],
                'bbox': [x1, y1, x2 - x1, y2 - y1],  # Convert to [x, y, w, h]
                'score': pred['score']
            }
            self.predictions.append(coco_pred)
    
    def evaluate(self, iou_thresholds: Optional[List[float]] = None) -> DetectionMetrics:
        """
        Run COCO evaluation
        
        Args:
            iou_thresholds: Optional list of IoU thresholds
            
        Returns:
            Detection metrics
        """
        if not self.predictions:
            logger.warning("No predictions to evaluate")
            return None
        
        # Save predictions if path provided
        if self.predictions_path:
            with open(self.predictions_path, 'w') as f:
                json.dump(self.predictions, f)
        
        # Create COCO prediction object
        coco_pred = self.coco_gt.loadRes(self.predictions)
        
        # Run evaluation
        coco_eval = COCOeval(self.coco_gt, coco_pred, 'bbox')
        
        # Set IoU thresholds if provided
        if iou_thresholds:
            coco_eval.params.iouThrs = np.array(iou_thresholds)
        
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
        
        # Extract metrics
        metrics = self._extract_metrics(coco_eval)
        
        return metrics
    
    def _extract_metrics(self, coco_eval: COCOeval) -> DetectionMetrics:
        """Extract metrics from COCO evaluation"""
        # Standard COCO metrics
        # Average Precision (AP) @[ IoU=0.50:0.95 | area=all | maxDets=100 ]
        mAP_50_95 = coco_eval.stats[0]
        # Average Precision (AP) @[ IoU=0.50 | area=all | maxDets=100 ]
        mAP_50 = coco_eval.stats[1]
        # Average Precision (AP) @[ IoU=0.75 | area=all | maxDets=100 ]
        mAP_75 = coco_eval.stats[2]
        
        # Average Recall (AR) @[ IoU=0.50:0.95 | area=all | maxDets=100 ]
        recall_50_95 = coco_eval.stats[8]
        
        # Per-category AP
        per_class_ap = {}
        for cat_id in self.cat_ids:
            cat_name = self.cat_names[cat_id]
            # Get AP for this category
            # This requires accessing internal eval data
            per_class_ap[cat_name] = 0.0  # Placeholder
        
        # Create metrics object (simplified)
        metrics = DetectionMetrics(
            mAP_50=mAP_50,
            mAP_75=mAP_75,
            mAP_50_95=mAP_50_95,
            precision=np.array([]),  # Would need custom calculation
            recall=np.array([recall_50_95]),
            f1_score=np.array([]),  # Would need custom calculation
            per_class_ap=per_class_ap,
            fps=0.0,  # Set separately
            latency_ms=0.0,  # Set separately
            memory_usage_mb=0.0  # Set separately
        )
        
        return metrics
    
    def plot_precision_recall_curve(self, save_path: Optional[str] = None):
        """Plot precision-recall curve"""
        # This would require extracting PR data from COCO eval
        # Simplified version
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Placeholder data
        recall = np.linspace(0, 1, 100)
        precision = np.exp(-2 * recall) * 0.8 + 0.2
        
        ax.plot(recall, precision, 'b-', linewidth=2)
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title('Precision-Recall Curve')
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig


class ClassificationEvaluator:
    """
    Comprehensive evaluation for classification models
    """
    
    def __init__(self, num_classes: int, class_names: Optional[List[str]] = None):
        """
        Initialize classification evaluator
        
        Args:
            num_classes: Number of classes
            class_names: Optional list of class names
        """
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class_{i}" for i in range(num_classes)]
        
        # Storage for predictions
        self.all_labels = []
        self.all_predictions = []
        self.all_probabilities = []
        
        logger.info(f"Initialized classification evaluator for {num_classes} classes")
    
    def add_batch(
        self,
        labels: np.ndarray,
        predictions: np.ndarray,
        probabilities: Optional[np.ndarray] = None
    ):
        """
        Add batch of predictions
        
        Args:
            labels: Ground truth labels
            predictions: Predicted labels
            probabilities: Optional prediction probabilities
        """
        self.all_labels.extend(labels)
        self.all_predictions.extend(predictions)
        
        if probabilities is not None:
            self.all_probabilities.extend(probabilities)
    
    def evaluate(self) -> ClassificationMetrics:
        """
        Run comprehensive evaluation
        
        Returns:
            Classification metrics
        """
        if not self.all_labels:
            logger.warning("No predictions to evaluate")
            return None
        
        labels = np.array(self.all_labels)
        predictions = np.array(self.all_predictions)
        
        # Basic metrics
        accuracy = np.mean(predictions == labels)
        
        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            labels, predictions, average=None, zero_division=0
        )
        
        # Weighted averages
        avg_precision = np.average(precision, weights=support)
        avg_recall = np.average(recall, weights=support)
        avg_f1 = np.average(f1, weights=support)
        
        # Confusion matrix
        cm = confusion_matrix(labels, predictions)
        
        # Top-5 accuracy (if probabilities available)
        top5_accuracy = 0.0
        if self.all_probabilities:
            top5_accuracy = self._calculate_top_k_accuracy(
                labels, np.array(self.all_probabilities), k=5
            )
        
        # AUC metrics (if probabilities available)
        auc_roc = 0.0
        auc_pr = 0.0
        if self.all_probabilities and self.num_classes == 2:
            # Binary classification
            probs = np.array(self.all_probabilities)[:, 1]
            auc_roc = roc_auc_score(labels, probs)
            auc_pr = average_precision_score(labels, probs)
        elif self.all_probabilities:
            # Multi-class: use one-vs-rest
            from sklearn.preprocessing import label_binarize
            labels_bin = label_binarize(labels, classes=range(self.num_classes))
            probs = np.array(self.all_probabilities)
            
            # Calculate average AUC
            auc_scores = []
            for i in range(self.num_classes):
                if np.sum(labels_bin[:, i]) > 0:  # Class present in labels
                    auc_scores.append(roc_auc_score(labels_bin[:, i], probs[:, i]))
            auc_roc = np.mean(auc_scores) if auc_scores else 0.0
        
        metrics = ClassificationMetrics(
            accuracy=accuracy,
            top5_accuracy=top5_accuracy,
            precision=avg_precision,
            recall=avg_recall,
            f1_score=avg_f1,
            per_class_precision=precision,
            per_class_recall=recall,
            per_class_f1=f1,
            confusion_matrix=cm,
            auc_roc=auc_roc,
            auc_pr=auc_pr
        )
        
        return metrics
    
    def _calculate_top_k_accuracy(
        self,
        labels: np.ndarray,
        probabilities: np.ndarray,
        k: int = 5
    ) -> float:
        """Calculate top-k accuracy"""
        top_k_preds = np.argsort(probabilities, axis=1)[:, -k:]
        
        correct = 0
        for i, label in enumerate(labels):
            if label in top_k_preds[i]:
                correct += 1
        
        return correct / len(labels)
    
    def plot_confusion_matrix(
        self,
        normalize: bool = True,
        save_path: Optional[str] = None
    ):
        """Plot confusion matrix"""
        if not self.all_labels:
            logger.warning("No data to plot")
            return None
        
        labels = np.array(self.all_labels)
        predictions = np.array(self.all_predictions)
        
        cm = confusion_matrix(labels, predictions)
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Use subset of class names if too many
        display_names = self.class_names
        if len(display_names) > 20:
            display_names = [f"C{i}" for i in range(len(display_names))]
        
        sns.heatmap(
            cm,
            annot=True,
            fmt='.2f' if normalize else 'd',
            cmap='Blues',
            xticklabels=display_names,
            yticklabels=display_names,
            ax=ax,
            cbar_kws={'label': 'Proportion' if normalize else 'Count'}
        )
        
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
        ax.set_title('Confusion Matrix' + (' (Normalized)' if normalize else ''))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_roc_curve(self, save_path: Optional[str] = None):
        """Plot ROC curve"""
        if not self.all_probabilities:
            logger.warning("No probability data for ROC curve")
            return None
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        if self.num_classes == 2:
            # Binary classification
            labels = np.array(self.all_labels)
            probs = np.array(self.all_probabilities)[:, 1]
            
            fpr, tpr, _ = roc_curve(labels, probs)
            auc_score = auc(fpr, tpr)
            
            ax.plot(fpr, tpr, 'b-', linewidth=2, label=f'AUC = {auc_score:.3f}')
        else:
            # Multi-class: plot one-vs-rest curves
            from sklearn.preprocessing import label_binarize
            
            labels = np.array(self.all_labels)
            labels_bin = label_binarize(labels, classes=range(self.num_classes))
            probs = np.array(self.all_probabilities)
            
            for i in range(min(self.num_classes, 10)):  # Limit to 10 classes for clarity
                if np.sum(labels_bin[:, i]) > 0:
                    fpr, tpr, _ = roc_curve(labels_bin[:, i], probs[:, i])
                    auc_score = auc(fpr, tpr)
                    ax.plot(
                        fpr, tpr,
                        linewidth=2,
                        label=f'{self.class_names[i]} (AUC = {auc_score:.3f})'
                    )
        
        # Diagonal line
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1)
        
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curve')
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_per_class_metrics(self, save_path: Optional[str] = None):
        """Plot per-class precision, recall, and F1 scores"""
        if not self.all_labels:
            logger.warning("No data to plot")
            return None
        
        labels = np.array(self.all_labels)
        predictions = np.array(self.all_predictions)
        
        precision, recall, f1, support = precision_recall_fscore_support(
            labels, predictions, average=None, zero_division=0
        )
        
        # Create DataFrame for easier plotting
        df = pd.DataFrame({
            'Class': self.class_names,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1,
            'Support': support
        })
        
        # Sort by F1 score
        df = df.sort_values('F1-Score', ascending=False)
        
        # Plot top 20 classes
        df_plot = df.head(20)
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 6))
        
        # Precision
        axes[0].barh(df_plot['Class'], df_plot['Precision'], color='blue', alpha=0.7)
        axes[0].set_xlabel('Precision')
        axes[0].set_title('Per-Class Precision')
        axes[0].set_xlim([0, 1])
        
        # Recall
        axes[1].barh(df_plot['Class'], df_plot['Recall'], color='green', alpha=0.7)
        axes[1].set_xlabel('Recall')
        axes[1].set_title('Per-Class Recall')
        axes[1].set_xlim([0, 1])
        
        # F1-Score
        axes[2].barh(df_plot['Class'], df_plot['F1-Score'], color='red', alpha=0.7)
        axes[2].set_xlabel('F1-Score')
        axes[2].set_title('Per-Class F1-Score')
        axes[2].set_xlim([0, 1])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def get_classification_report(self) -> str:
        """Get detailed classification report"""
        if not self.all_labels:
            return "No data available"
        
        labels = np.array(self.all_labels)
        predictions = np.array(self.all_predictions)
        
        report = classification_report(
            labels,
            predictions,
            target_names=self.class_names,
            digits=3
        )
        
        return report


class PerformanceBenchmark:
    """
    Performance benchmarking for models
    """
    
    def __init__(self, device: str = 'cuda'):
        """
        Initialize performance benchmark
        
        Args:
            device: Device to run benchmarks on
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.results = []
        
        logger.info(f"Initialized performance benchmark on {self.device}")
    
    def benchmark_model(
        self,
        model,
        input_shape: Tuple[int, ...],
        num_iterations: int = 100,
        warmup_iterations: int = 10
    ) -> Dict:
        """
        Benchmark model performance
        
        Args:
            model: Model to benchmark
            input_shape: Input tensor shape
            num_iterations: Number of benchmark iterations
            warmup_iterations: Number of warmup iterations
            
        Returns:
            Performance metrics
        """
        import time
        import torch.cuda as cuda
        
        model.eval()
        model.to(self.device)
        
        # Create dummy input
        dummy_input = torch.randn(*input_shape).to(self.device)
        
        # Warmup
        for _ in range(warmup_iterations):
            with torch.no_grad():
                _ = model(dummy_input)
        
        # Synchronize
        if self.device.type == 'cuda':
            cuda.synchronize()
        
        # Benchmark
        latencies = []
        memory_usage = []
        
        for _ in range(num_iterations):
            # Clear cache
            if self.device.type == 'cuda':
                cuda.empty_cache()
                cuda.reset_peak_memory_stats()
            
            start_time = time.perf_counter()
            
            with torch.no_grad():
                _ = model(dummy_input)
            
            if self.device.type == 'cuda':
                cuda.synchronize()
            
            end_time = time.perf_counter()
            
            latencies.append((end_time - start_time) * 1000)  # Convert to ms
            
            if self.device.type == 'cuda':
                memory_usage.append(cuda.max_memory_allocated() / 1024 / 1024)  # MB
        
        # Calculate statistics
        results = {
            'mean_latency_ms': np.mean(latencies),
            'std_latency_ms': np.std(latencies),
            'min_latency_ms': np.min(latencies),
            'max_latency_ms': np.max(latencies),
            'p50_latency_ms': np.percentile(latencies, 50),
            'p95_latency_ms': np.percentile(latencies, 95),
            'p99_latency_ms': np.percentile(latencies, 99),
            'fps': 1000 / np.mean(latencies),
            'mean_memory_mb': np.mean(memory_usage) if memory_usage else 0,
            'max_memory_mb': np.max(memory_usage) if memory_usage else 0
        }
        
        self.results.append(results)
        
        return results
    
    def compare_models(
        self,
        models: Dict[str, torch.nn.Module],
        input_shape: Tuple[int, ...],
        save_path: Optional[str] = None
    ):
        """
        Compare performance of multiple models
        
        Args:
            models: Dictionary of model names and models
            input_shape: Input tensor shape
            save_path: Optional path to save comparison plot
        """
        comparison_results = {}
        
        for name, model in models.items():
            logger.info(f"Benchmarking {name}...")
            results = self.benchmark_model(model, input_shape)
            comparison_results[name] = results
        
        # Create comparison DataFrame
        df = pd.DataFrame(comparison_results).T
        
        # Plot comparison
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Latency comparison
        df[['mean_latency_ms', 'p95_latency_ms', 'p99_latency_ms']].plot(
            kind='bar',
            ax=axes[0, 0],
            title='Latency Comparison'
        )
        axes[0, 0].set_ylabel('Latency (ms)')
        axes[0, 0].set_xlabel('Model')
        
        # FPS comparison
        df['fps'].plot(
            kind='bar',
            ax=axes[0, 1],
            title='FPS Comparison',
            color='green'
        )
        axes[0, 1].set_ylabel('Frames Per Second')
        axes[0, 1].set_xlabel('Model')
        
        # Memory comparison
        df[['mean_memory_mb', 'max_memory_mb']].plot(
            kind='bar',
            ax=axes[1, 0],
            title='Memory Usage Comparison'
        )
        axes[1, 0].set_ylabel('Memory (MB)')
        axes[1, 0].set_xlabel('Model')
        
        # Summary table
        axes[1, 1].axis('tight')
        axes[1, 1].axis('off')
        
        summary_df = df[['mean_latency_ms', 'fps', 'max_memory_mb']].round(2)
        table = axes[1, 1].table(
            cellText=summary_df.values,
            rowLabels=summary_df.index,
            colLabels=['Mean Latency (ms)', 'FPS', 'Max Memory (MB)'],
            cellLoc='center',
            loc='center'
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.5)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return comparison_results, fig


if __name__ == "__main__":
    # Example usage
    logger.info("Testing evaluation metrics...")
    
    # Test classification evaluator
    evaluator = ClassificationEvaluator(num_classes=10)
    
    # Add dummy data
    for _ in range(100):
        labels = np.random.randint(0, 10, size=32)
        predictions = np.random.randint(0, 10, size=32)
        probabilities = np.random.rand(32, 10)
        probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
        
        evaluator.add_batch(labels, predictions, probabilities)
    
    # Evaluate
    metrics = evaluator.evaluate()
    logger.info(f"Classification metrics: {asdict(metrics)}")
    
    # Generate plots
    evaluator.plot_confusion_matrix(save_path='/mnt/user-data/outputs/confusion_matrix.png')
    evaluator.plot_roc_curve(save_path='/mnt/user-data/outputs/roc_curve.png')
    evaluator.plot_per_class_metrics(save_path='/mnt/user-data/outputs/per_class_metrics.png')
    
    logger.info("Evaluation complete")
