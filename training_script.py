"""
Unified Training Script
MSc Dissertation: Fishing Activity Monitoring
Handles training for all detection and classification models
Author: [Your Name]
Date: 2024
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from pathlib import Path
import logging
import yaml
import argparse
from tqdm import tqdm
import time
import json
from typing import Dict, List, Optional, Tuple
import wandb
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Unified trainer for detection and classification models
    Supports distributed training, mixed precision, and experiment tracking
    """
    
    def __init__(
        self,
        model,
        data_module,
        config: Dict,
        experiment_name: str = "fish_detection"
    ):
        """
        Initialize trainer
        
        Args:
            model: Model instance (detector or classifier)
            data_module: Data module with train/val/test loaders
            config: Training configuration
            experiment_name: Name for experiment tracking
        """
        self.model = model
        self.data_module = data_module
        self.config = config
        self.experiment_name = experiment_name
        
        # Device configuration
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_cuda = torch.cuda.is_available()
        
        # Training configuration
        self.num_epochs = config.get('num_epochs', 100)
        self.early_stopping_patience = config.get('early_stopping_patience', 10)
        self.checkpoint_dir = Path(config.get('checkpoint_dir', './checkpoints'))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize tracking
        self.use_wandb = config.get('use_wandb', False)
        self.use_tensorboard = config.get('use_tensorboard', True)
        
        if self.use_wandb:
            self._init_wandb()
        
        if self.use_tensorboard:
            self.writer = SummaryWriter(f'runs/{experiment_name}')
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_metric = float('-inf') if config.get('maximize_metric', True) else float('inf')
        self.best_metric_name = config.get('best_metric_name', 'val_accuracy')
        self.patience_counter = 0
        
        # Metrics tracking
        self.train_metrics = defaultdict(list)
        self.val_metrics = defaultdict(list)
        
        logger.info(f"Initialized trainer for {experiment_name}")
        logger.info(f"Using device: {self.device}")
        logger.info(f"Checkpoint directory: {self.checkpoint_dir}")
    
    def _init_wandb(self):
        """Initialize Weights & Biases tracking"""
        wandb.init(
            project=self.config.get('wandb_project', 'fish-detection'),
            name=self.experiment_name,
            config=self.config,
            tags=self.config.get('tags', ['training'])
        )
        
        # Watch model
        wandb.watch(self.model.model, log='all', log_freq=100)
        
        logger.info("Initialized Weights & Biases tracking")
    
    def train(self):
        """Main training loop"""
        logger.info(f"Starting training for {self.num_epochs} epochs")
        
        # Get data loaders
        train_loader = self.data_module.train_dataloader()
        val_loader = self.data_module.val_dataloader()
        
        # Training loop
        for epoch in range(self.current_epoch, self.num_epochs):
            self.current_epoch = epoch
            
            # Training phase
            train_metrics = self._train_epoch(train_loader, epoch)
            
            # Validation phase
            val_metrics = self._validate(val_loader, epoch)
            
            # Learning rate scheduling
            if hasattr(self.model, 'lr_scheduler'):
                self.model.lr_scheduler.step()
                current_lr = self.model.optimizer.param_groups[0]['lr']
                logger.info(f"Learning rate: {current_lr:.6f}")
            
            # Progressive unfreezing (for classifiers)
            if hasattr(self.model, 'unfreeze_layers'):
                self.model.unfreeze_layers(epoch)
            
            # Log metrics
            self._log_metrics(train_metrics, val_metrics, epoch)
            
            # Checkpointing
            is_best = self._check_improvement(val_metrics)
            self._save_checkpoint(is_best, train_metrics, val_metrics)
            
            # Early stopping
            if self._check_early_stopping():
                logger.info(f"Early stopping triggered at epoch {epoch}")
                break
            
            # Print epoch summary
            self._print_epoch_summary(epoch, train_metrics, val_metrics)
        
        # Final evaluation
        logger.info("Training completed. Running final evaluation...")
        test_loader = self.data_module.test_dataloader()
        test_metrics = self._test(test_loader)
        
        # Save final results
        self._save_final_results(test_metrics)
        
        # Cleanup
        if self.use_tensorboard:
            self.writer.close()
        
        if self.use_wandb:
            wandb.finish()
        
        return test_metrics
    
    def _train_epoch(self, train_loader: DataLoader, epoch: int) -> Dict:
        """Train for one epoch"""
        self.model.model.train()
        
        epoch_metrics = defaultdict(float)
        num_batches = len(train_loader)
        
        # Progress bar
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.num_epochs} [Train]")
        
        for batch_idx, batch_data in enumerate(pbar):
            # Handle different data formats
            if isinstance(batch_data, tuple) and len(batch_data) == 2:
                if self.data_module.mode == 'detection':
                    images, targets = batch_data
                else:  # classification
                    images, labels = batch_data
                    targets = labels
            else:
                raise ValueError(f"Unexpected batch format: {type(batch_data)}")
            
            # Training step
            if self.data_module.mode == 'detection':
                batch_metrics = self.model.train_step(images, targets)
            else:  # classification
                batch_metrics = self.model.train_step(images, targets)
            
            # Accumulate metrics
            for key, value in batch_metrics.items():
                epoch_metrics[key] += value
            
            # Update progress bar
            pbar.set_postfix({
                'loss': batch_metrics.get('loss', batch_metrics.get('total_loss', 0)),
                'acc': batch_metrics.get('accuracy', 0)
            })
            
            # Log to tensorboard
            if self.use_tensorboard and batch_idx % 10 == 0:
                for key, value in batch_metrics.items():
                    self.writer.add_scalar(
                        f'train_batch/{key}',
                        value,
                        self.global_step
                    )
            
            # Log to wandb
            if self.use_wandb and batch_idx % 10 == 0:
                wandb.log({
                    f'train_batch/{key}': value
                    for key, value in batch_metrics.items()
                })
            
            self.global_step += 1
        
        # Average metrics
        for key in epoch_metrics:
            epoch_metrics[key] /= num_batches
            self.train_metrics[key].append(epoch_metrics[key])
        
        return dict(epoch_metrics)
    
    def _validate(self, val_loader: DataLoader, epoch: int) -> Dict:
        """Validate model"""
        self.model.model.eval()
        
        epoch_metrics = defaultdict(float)
        num_batches = len(val_loader)
        
        # For classification: collect all predictions for detailed metrics
        if self.data_module.mode == 'classification':
            all_preds = []
            all_labels = []
        
        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{self.num_epochs} [Val]")
            
            for batch_idx, batch_data in enumerate(pbar):
                # Handle different data formats
                if isinstance(batch_data, tuple) and len(batch_data) == 2:
                    if self.data_module.mode == 'detection':
                        images, targets = batch_data
                    else:  # classification
                        images, labels = batch_data
                        targets = labels
                else:
                    raise ValueError(f"Unexpected batch format: {type(batch_data)}")
                
                # Move to device
                if self.data_module.mode == 'detection':
                    images = [img.to(self.device) for img in images]
                    targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]
                else:
                    images = images.to(self.device)
                    labels = labels.to(self.device)
                
                # Forward pass
                if self.data_module.mode == 'detection':
                    # For detection, we need to compute metrics differently
                    outputs = self.model.predict(images)
                    # Simplified metric calculation for detection
                    batch_metrics = {
                        'val_loss': 0.0,  # Would need proper loss calculation
                        'val_mAP': 0.0  # Would need COCO eval
                    }
                else:
                    # Classification
                    outputs = self.model.model(images)
                    loss = nn.CrossEntropyLoss()(outputs, labels)
                    
                    _, preds = torch.max(outputs, 1)
                    accuracy = (preds == labels).float().mean()
                    
                    batch_metrics = {
                        'val_loss': loss.item(),
                        'val_accuracy': accuracy.item()
                    }
                    
                    # Collect predictions
                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
                
                # Accumulate metrics
                for key, value in batch_metrics.items():
                    epoch_metrics[key] += value
                
                # Update progress bar
                pbar.set_postfix({
                    'loss': batch_metrics.get('val_loss', 0),
                    'acc': batch_metrics.get('val_accuracy', 0)
                })
        
        # Average metrics
        for key in epoch_metrics:
            epoch_metrics[key] /= num_batches
            self.val_metrics[key].append(epoch_metrics[key])
        
        # Calculate detailed metrics for classification
        if self.data_module.mode == 'classification' and all_preds:
            from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
            
            precision, recall, f1, _ = precision_recall_fscore_support(
                all_labels, all_preds, average='weighted', zero_division=0
            )
            
            epoch_metrics['val_precision'] = precision
            epoch_metrics['val_recall'] = recall
            epoch_metrics['val_f1'] = f1
        
        return dict(epoch_metrics)
    
    def _test(self, test_loader: DataLoader) -> Dict:
        """Test model on test set"""
        self.model.model.eval()
        
        test_metrics = defaultdict(float)
        num_batches = len(test_loader)
        
        # Collect all predictions
        all_preds = []
        all_labels = []
        all_scores = []
        
        with torch.no_grad():
            pbar = tqdm(test_loader, desc="Testing")
            
            for batch_idx, batch_data in enumerate(pbar):
                if isinstance(batch_data, tuple) and len(batch_data) == 2:
                    if self.data_module.mode == 'detection':
                        images, targets = batch_data
                    else:
                        images, labels = batch_data
                else:
                    raise ValueError(f"Unexpected batch format: {type(batch_data)}")
                
                if self.data_module.mode == 'detection':
                    # Detection testing
                    images = [img.to(self.device) for img in images]
                    outputs = self.model.predict(images)
                    # Would need COCO evaluation here
                    test_metrics['test_mAP'] += 0.0  # Placeholder
                else:
                    # Classification testing
                    images = images.to(self.device)
                    labels_dev = labels.to(self.device)
                    
                    outputs = self.model.model(images)
                    loss = nn.CrossEntropyLoss()(outputs, labels_dev)
                    
                    probs = torch.softmax(outputs, dim=1)
                    scores, preds = torch.max(probs, 1)
                    
                    test_metrics['test_loss'] += loss.item()
                    test_metrics['test_accuracy'] += (preds == labels_dev).float().mean().item()
                    
                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
                    all_scores.extend(scores.cpu().numpy())
        
        # Average metrics
        for key in test_metrics:
            test_metrics[key] /= num_batches
        
        # Detailed classification metrics
        if self.data_module.mode == 'classification' and all_preds:
            from sklearn.metrics import (
                precision_recall_fscore_support,
                confusion_matrix,
                classification_report
            )
            
            precision, recall, f1, support = precision_recall_fscore_support(
                all_labels, all_preds, average='weighted', zero_division=0
            )
            
            test_metrics['test_precision'] = precision
            test_metrics['test_recall'] = recall
            test_metrics['test_f1'] = f1
            
            # Per-class metrics
            class_report = classification_report(
                all_labels,
                all_preds,
                output_dict=True
            )
            test_metrics['classification_report'] = class_report
            
            # Confusion matrix
            test_metrics['confusion_matrix'] = confusion_matrix(all_labels, all_preds).tolist()
        
        return dict(test_metrics)
    
    def _log_metrics(self, train_metrics: Dict, val_metrics: Dict, epoch: int):
        """Log metrics to tracking systems"""
        # TensorBoard
        if self.use_tensorboard:
            for key, value in train_metrics.items():
                self.writer.add_scalar(f'train_epoch/{key}', value, epoch)
            for key, value in val_metrics.items():
                self.writer.add_scalar(f'val_epoch/{key}', value, epoch)
        
        # Weights & Biases
        if self.use_wandb:
            wandb.log({
                **{f'train/{k}': v for k, v in train_metrics.items()},
                **{f'val/{k}': v for k, v in val_metrics.items()},
                'epoch': epoch
            })
    
    def _check_improvement(self, val_metrics: Dict) -> bool:
        """Check if validation metrics improved"""
        current_metric = val_metrics.get(self.best_metric_name, 0)
        
        if self.config.get('maximize_metric', True):
            is_better = current_metric > self.best_metric
        else:
            is_better = current_metric < self.best_metric
        
        if is_better:
            self.best_metric = current_metric
            self.patience_counter = 0
            return True
        else:
            self.patience_counter += 1
            return False
    
    def _check_early_stopping(self) -> bool:
        """Check if early stopping should be triggered"""
        return self.patience_counter >= self.early_stopping_patience
    
    def _save_checkpoint(
        self,
        is_best: bool,
        train_metrics: Dict,
        val_metrics: Dict
    ):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'best_metric': self.best_metric,
            'config': self.config
        }
        
        # Save latest checkpoint
        checkpoint_path = self.checkpoint_dir / 'checkpoint_latest.pth'
        self.model.save_checkpoint(checkpoint_path, checkpoint)
        
        # Save best checkpoint
        if is_best:
            best_path = self.checkpoint_dir / 'checkpoint_best.pth'
            self.model.save_checkpoint(best_path, checkpoint)
            logger.info(f"New best model saved with {self.best_metric_name}: {self.best_metric:.4f}")
        
        # Save periodic checkpoint
        if (self.current_epoch + 1) % 10 == 0:
            epoch_path = self.checkpoint_dir / f'checkpoint_epoch_{self.current_epoch+1}.pth'
            self.model.save_checkpoint(epoch_path, checkpoint)
    
    def _save_final_results(self, test_metrics: Dict):
        """Save final test results"""
        results = {
            'test_metrics': test_metrics,
            'best_val_metric': self.best_metric,
            'best_val_metric_name': self.best_metric_name,
            'total_epochs': self.current_epoch + 1,
            'config': self.config,
            'train_history': dict(self.train_metrics),
            'val_history': dict(self.val_metrics)
        }
        
        # Save as JSON
        results_path = self.checkpoint_dir / 'final_results.json'
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        logger.info(f"Final results saved to {results_path}")
        
        # Log to wandb
        if self.use_wandb:
            wandb.log({'test_metrics': test_metrics})
            wandb.save(str(results_path))
    
    def _print_epoch_summary(
        self,
        epoch: int,
        train_metrics: Dict,
        val_metrics: Dict
    ):
        """Print epoch summary"""
        summary = f"\nEpoch {epoch+1}/{self.num_epochs} Summary:\n"
        summary += "=" * 50 + "\n"
        
        # Training metrics
        summary += "Training:\n"
        for key, value in train_metrics.items():
            summary += f"  {key}: {value:.4f}\n"
        
        # Validation metrics
        summary += "Validation:\n"
        for key, value in val_metrics.items():
            summary += f"  {key}: {value:.4f}\n"
        
        # Best metric
        summary += f"Best {self.best_metric_name}: {self.best_metric:.4f}\n"
        summary += f"Patience: {self.patience_counter}/{self.early_stopping_patience}\n"
        summary += "=" * 50
        
        logger.info(summary)


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    """Main training script"""
    parser = argparse.ArgumentParser(description='Train fish detection/classification models')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--model', type=str, required=True,
                       choices=['yolov8', 'faster_rcnn', 'detr', 'resnet50', 'efficientnet_b0'],
                       help='Model to train')
    parser.add_argument('--mode', type=str, required=True,
                       choices=['detection', 'classification'],
                       help='Training mode')
    parser.add_argument('--data_dir', type=str, required=True, help='Path to data directory')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    parser.add_argument('--experiment_name', type=str, default=None, help='Experiment name')

    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Extract nested configuration sections
    dataset_cfg = config.get('dataset', {})
    training_cfg = config.get('training', {})
    detection_cfgs = config.get('detection', {})
    classification_cfgs = config.get('classification', {})

    # Dataset and path settings (flatten into top-level keys)
    config['data_dir'] = args.data_dir or dataset_cfg.get('data_dir')
    config['annotations_dir'] = dataset_cfg.get('annotations_dir')
    config['train_split'] = dataset_cfg.get('train_split', 0.7)
    config['val_split'] = dataset_cfg.get('val_split', 0.15)
    config['test_split'] = dataset_cfg.get('test_split', 0.15)
    config['num_classes'] = dataset_cfg.get('num_classes', config.get('num_classes', 100))

    # Training settings (also flattened)
    config['batch_size'] = training_cfg.get('batch_size', config.get('batch_size', 16))
    config['num_epochs'] = training_cfg.get('num_epochs', config.get('num_epochs', 100))
    config['early_stopping_patience'] = training_cfg.get(
        'early_stopping_patience',
        config.get('early_stopping_patience', 10)
    )
    config['maximize_metric'] = training_cfg.get('maximize_metric', config.get('maximize_metric', True))
    config['best_metric_name'] = training_cfg.get('best_metric_name', config.get('best_metric_name', 'val_accuracy'))

    # Override with command line arguments
    config['model_type'] = args.model
    config['mode'] = args.mode
    config['data_dir'] = args.data_dir

    # Set experiment name
    experiment_name = args.experiment_name or f"{args.model}_{args.mode}_{time.strftime('%Y%m%d_%H%M%S')}"

    logger.info(f"Starting experiment: {experiment_name}")
    logger.info(f"Configuration: {config}")

    # Create data module
    from data_pipeline import FishNetDataModule

    data_module = FishNetDataModule(
        data_dir=config['data_dir'],
        annotations_dir=config['annotations_dir'],
        batch_size=config['batch_size'],
        num_workers=config['num_workers'],
        train_split=config.get('train_split', 0.7),
        val_split=config.get('val_split', 0.15),
        test_split=config.get('test_split', 0.15),
        mode=args.mode,
        seed=config.get('seed', 42),
    )

    # Create model
    if args.mode == 'detection':
        from detection_models import create_detector
        # Use detector-specific configuration section
        model_cfg = detection_cfgs.get(args.model, {}) or {}
        model_cfg = dict(model_cfg)
        # Ensure num_classes is set for the detector
        model_cfg.setdefault('num_classes', config.get('num_classes', 100))
        model = create_detector(args.model, model_cfg)
    else:
        from classification_models import create_classifier
        # Use classifier-specific configuration section
        model_cfg = classification_cfgs.get(args.model, {}) or {}
        model_cfg = dict(model_cfg)
        # Ensure num_classes and mixed precision flags are set for the classifier
        model_cfg.setdefault('num_classes', config.get('num_classes', 100))
        if 'mixed_precision' in config:
            model_cfg.setdefault('use_mixed_precision', config['mixed_precision'])
        model = create_classifier(args.model, model_cfg)

    # Resume from checkpoint if specified
    if args.resume:
        logger.info(f"Resuming from checkpoint: {args.resume}")
        model.load_checkpoint(args.resume)

    # Create trainer
    trainer = ModelTrainer(
        model=model,
        data_module=data_module,
        config=config,
        experiment_name=experiment_name
    )

    # Train model
    test_metrics = trainer.train()

    # Print final results
    logger.info("\nFinal Test Results:")
    logger.info("=" * 50)
    for key, value in test_metrics.items():
        if not isinstance(value, (dict, list)):
            logger.info(f"{key}: {value:.4f}")
    logger.info("=" * 50)

    logger.info("Training completed successfully!")



if __name__ == "__main__":
    main()
