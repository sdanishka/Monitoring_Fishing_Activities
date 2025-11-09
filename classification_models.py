"""
Classification Models Implementation
MSc Dissertation: Fishing Activity Monitoring
Implements ResNet50 and EfficientNet-B0 for fish species classification
Author: [Your Name]
Date: 2024
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
from pathlib import Path
import logging
import timm
from torchvision import models, transforms
from torch.cuda.amp import autocast, GradScaler
from abc import ABC, abstractmethod

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BaseClassifier(ABC):
    """Abstract base class for classification models"""
    
    @abstractmethod
    def __init__(self, config: Dict):
        """Initialize classifier with configuration"""
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.scaler = GradScaler()  # For mixed precision training
        
    @abstractmethod
    def train_step(self, images: Tensor, labels: Tensor) -> Dict:
        """Single training step"""
        pass
    
    @abstractmethod
    def predict(self, images: Tensor) -> Tensor:
        """Inference on images"""
        pass
    
    @abstractmethod
    def save_checkpoint(self, path: str, metrics: Dict = None):
        """Save model checkpoint"""
        pass
    
    @abstractmethod
    def load_checkpoint(self, path: str):
        """Load model checkpoint"""
        pass
    
    def evaluate(self, dataloader) -> Dict:
        """Evaluate model on validation/test set"""
        self.model.eval()
        
        all_preds = []
        all_labels = []
        total_loss = 0
        
        criterion = nn.CrossEntropyLoss()
        
        with torch.no_grad():
            for batch_idx, (images, labels) in enumerate(dataloader):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                
                # Predictions
                _, preds = torch.max(outputs, 1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                total_loss += loss.item()
        
        # Calculate metrics
        metrics = self._calculate_metrics(all_preds, all_labels)
        metrics['avg_loss'] = total_loss / len(dataloader)
        
        return metrics
    
    def _calculate_metrics(self, preds: List, labels: List) -> Dict:
        """Calculate classification metrics"""
        from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
        
        preds = np.array(preds)
        labels = np.array(labels)
        
        # Overall metrics
        accuracy = accuracy_score(labels, preds)
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, preds, average='weighted', zero_division=0
        )
        
        # Top-5 accuracy (if applicable)
        top5_accuracy = self._calculate_top5_accuracy(preds, labels) if hasattr(self, 'last_outputs') else 0
        
        # Per-class metrics
        class_precision, class_recall, class_f1, support = precision_recall_fscore_support(
            labels, preds, average=None, zero_division=0
        )
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'top5_accuracy': top5_accuracy,
            'class_precision': class_precision,
            'class_recall': class_recall,
            'class_f1': class_f1,
            'support': support,
            'confusion_matrix': confusion_matrix(labels, preds)
        }
    
    def _calculate_top5_accuracy(self, outputs: Tensor, labels: Tensor) -> float:
        """Calculate top-5 accuracy"""
        _, top5_preds = outputs.topk(5, dim=1, largest=True, sorted=True)
        correct = top5_preds.eq(labels.view(-1, 1).expand_as(top5_preds))
        top5_accuracy = correct.any(dim=1).float().mean().item()
        return top5_accuracy


class ResNet50Classifier(BaseClassifier):
    """
    ResNet50 implementation for fish species classification
    """
    
    def __init__(self, config: Dict):
        """
        Initialize ResNet50 classifier
        
        Args:
            config: Configuration dictionary containing:
                - num_classes: Number of fish species
                - pretrained: Use ImageNet pretrained weights
                - freeze_backbone: Freeze early layers initially
                - dropout_rate: Dropout rate for classifier head
                - learning_rate: Initial learning rate
                - use_mixed_precision: Enable mixed precision training
        """
        super().__init__(config)
        
        self.num_classes = config.get('num_classes', 100)
        self.pretrained = config.get('pretrained', True)
        self.freeze_backbone = config.get('freeze_backbone', True)
        self.dropout_rate = config.get('dropout_rate', 0.2)
        self.use_mixed_precision = config.get('use_mixed_precision', True)
        
        # Create model
        self.model = models.resnet50(pretrained=self.pretrained)
        
        # Freeze backbone if specified
        if self.freeze_backbone:
            for param in self.model.parameters():
                param.requires_grad = False
        
        # Replace classifier head
        num_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(self.dropout_rate),
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate),
            nn.Linear(512, self.num_classes)
        )
        
        # Ensure classifier parameters are trainable
        for param in self.model.fc.parameters():
            param.requires_grad = True
        
        self.model.to(self.device)
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss(
            label_smoothing=config.get('label_smoothing', 0.1)
        )
        
        # Optimizer (only optimize trainable parameters)
        trainable_params = filter(lambda p: p.requires_grad, self.model.parameters())
        self.optimizer = torch.optim.Adam(
            trainable_params,
            lr=config.get('learning_rate', 0.001),
            weight_decay=config.get('weight_decay', 1e-4)
        )
        
        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config.get('num_epochs', 100),
            eta_min=config.get('min_lr', 1e-6)
        )
        
        # Progressive unfreezing schedule
        self.unfreeze_schedule = config.get('unfreeze_schedule', {
            10: ['layer4'],
            20: ['layer3', 'layer4'],
            30: ['layer2', 'layer3', 'layer4'],
            40: None  # Unfreeze all
        })
        
        self.current_epoch = 0
        
        logger.info(f"Initialized ResNet50 classifier with {self.num_classes} classes")
        logger.info(f"Trainable parameters: {sum(p.numel() for p in self.model.parameters() if p.requires_grad):,}")
        
    def unfreeze_layers(self, epoch: int):
        """Progressive unfreezing of layers"""
        if not self.freeze_backbone or not self.unfreeze_schedule:
            return
        
        for unfreeze_epoch, layers in self.unfreeze_schedule.items():
            if epoch == unfreeze_epoch:
                if layers is None:
                    # Unfreeze all
                    for param in self.model.parameters():
                        param.requires_grad = True
                    logger.info(f"Epoch {epoch}: Unfroze all layers")
                else:
                    # Unfreeze specific layers
                    for name, module in self.model.named_modules():
                        if any(layer in name for layer in layers):
                            for param in module.parameters():
                                param.requires_grad = True
                    logger.info(f"Epoch {epoch}: Unfroze layers {layers}")
                
                # Update optimizer with new parameters
                trainable_params = filter(lambda p: p.requires_grad, self.model.parameters())
                self.optimizer = torch.optim.Adam(
                    trainable_params,
                    lr=self.optimizer.param_groups[0]['lr'],
                    weight_decay=self.config.get('weight_decay', 1e-4)
                )
    
    def train_step(self, images: Tensor, labels: Tensor) -> Dict:
        """
        Single training step with mixed precision support
        
        Args:
            images: Batch of images
            labels: Batch of labels
            
        Returns:
            Dictionary of losses and metrics
        """
        self.model.train()
        
        # Move to device
        images = images.to(self.device)
        labels = labels.to(self.device)
        
        # Mixed precision training
        if self.use_mixed_precision:
            with autocast():
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
            
            # Backward pass
            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            # Standard training
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
        
        # Calculate accuracy
        _, preds = torch.max(outputs, 1)
        accuracy = (preds == labels).float().mean()
        
        # Top-5 accuracy
        _, top5_preds = outputs.topk(5, dim=1, largest=True, sorted=True)
        top5_correct = top5_preds.eq(labels.view(-1, 1).expand_as(top5_preds))
        top5_accuracy = top5_correct.any(dim=1).float().mean()
        
        return {
            'loss': loss.item(),
            'accuracy': accuracy.item(),
            'top5_accuracy': top5_accuracy.item()
        }
    
    def predict(self, images: Tensor, return_probs: bool = False) -> Tensor:
        """
        Run inference on images
        
        Args:
            images: Batch of images
            return_probs: Return probabilities instead of class indices
            
        Returns:
            Predictions (class indices or probabilities)
        """
        self.model.eval()
        
        images = images.to(self.device)
        
        with torch.no_grad():
            if self.use_mixed_precision:
                with autocast():
                    outputs = self.model(images)
            else:
                outputs = self.model(images)
            
            if return_probs:
                return F.softmax(outputs, dim=1)
            else:
                _, preds = torch.max(outputs, 1)
                return preds
    
    def save_checkpoint(self, path: str, metrics: Dict = None):
        """Save model checkpoint"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'scaler_state_dict': self.scaler.state_dict(),
            'config': self.config,
            'current_epoch': self.current_epoch,
            'metrics': metrics
        }
        torch.save(checkpoint, path)
        logger.info(f"Saved ResNet50 checkpoint to {path}")
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        self.current_epoch = checkpoint.get('current_epoch', 0)
        logger.info(f"Loaded ResNet50 checkpoint from {path}")
        if checkpoint.get('metrics'):
            logger.info(f"Checkpoint metrics: {checkpoint['metrics']}")


class EfficientNetB0Classifier(BaseClassifier):
    """
    EfficientNet-B0 implementation for fish species classification
    """
    
    def __init__(self, config: Dict):
        """
        Initialize EfficientNet-B0 classifier
        
        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        
        self.num_classes = config.get('num_classes', 100)
        self.pretrained = config.get('pretrained', True)
        self.drop_rate = config.get('drop_rate', 0.2)
        self.drop_path_rate = config.get('drop_path_rate', 0.2)
        self.use_mixed_precision = config.get('use_mixed_precision', True)
        
        # Create model using timm
        if self.pretrained:
            self.model = timm.create_model(
                'efficientnet_b0',
                pretrained=True,
                num_classes=self.num_classes,
                drop_rate=self.drop_rate,
                drop_path_rate=self.drop_path_rate
            )
        else:
            self.model = timm.create_model(
                'efficientnet_b0',
                pretrained=False,
                num_classes=self.num_classes,
                drop_rate=self.drop_rate,
                drop_path_rate=self.drop_path_rate
            )
        
        self.model.to(self.device)
        
        # Loss function with label smoothing
        self.criterion = nn.CrossEntropyLoss(
            label_smoothing=config.get('label_smoothing', 0.1)
        )
        
        # Optimizer with different learning rates for backbone and head
        backbone_params = []
        head_params = []
        
        for name, param in self.model.named_parameters():
            if 'classifier' in name or 'bn2' in name:
                head_params.append(param)
            else:
                backbone_params.append(param)
        
        self.optimizer = torch.optim.AdamW([
            {'params': backbone_params, 'lr': config.get('backbone_lr', 1e-4)},
            {'params': head_params, 'lr': config.get('head_lr', 1e-3)}
        ], weight_decay=config.get('weight_decay', 1e-5))
        
        # Learning rate scheduler with warmup
        self.warmup_epochs = config.get('warmup_epochs', 5)
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=[config.get('backbone_lr', 1e-4), config.get('head_lr', 1e-3)],
            epochs=config.get('num_epochs', 100),
            steps_per_epoch=config.get('steps_per_epoch', 100),
            pct_start=0.1,
            anneal_strategy='cos',
            div_factor=25,
            final_div_factor=1000
        )
        
        # Stochastic depth (drop path) scheduling
        self.stochastic_depth_rate = config.get('stochastic_depth_rate', 0.2)
        
        # Exponential Moving Average for better generalization
        self.use_ema = config.get('use_ema', True)
        if self.use_ema:
            from torch_ema import ExponentialMovingAverage
            self.ema = ExponentialMovingAverage(
                self.model.parameters(),
                decay=config.get('ema_decay', 0.9999)
            )
        
        self.current_epoch = 0
        
        logger.info(f"Initialized EfficientNet-B0 classifier with {self.num_classes} classes")
        logger.info(f"Total parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        logger.info(f"Trainable parameters: {sum(p.numel() for p in self.model.parameters() if p.requires_grad):,}")
    
    def train_step(self, images: Tensor, labels: Tensor) -> Dict:
        """
        Single training step with advanced techniques
        
        Args:
            images: Batch of images
            labels: Batch of labels
            
        Returns:
            Dictionary of losses and metrics
        """
        self.model.train()
        
        # Move to device
        images = images.to(self.device)
        labels = labels.to(self.device)
        
        # Mixup augmentation
        if self.config.get('use_mixup', True) and np.random.random() < 0.5:
            images, labels_a, labels_b, lam = self._mixup_data(images, labels)
            
            # Mixed precision training
            if self.use_mixed_precision:
                with autocast():
                    outputs = self.model(images)
                    loss = lam * self.criterion(outputs, labels_a) + \
                           (1 - lam) * self.criterion(outputs, labels_b)
            else:
                outputs = self.model(images)
                loss = lam * self.criterion(outputs, labels_a) + \
                       (1 - lam) * self.criterion(outputs, labels_b)
        else:
            # Standard training
            if self.use_mixed_precision:
                with autocast():
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
        
        # Backward pass
        self.optimizer.zero_grad()
        
        if self.use_mixed_precision:
            self.scaler.scale(loss).backward()
            
            # Gradient clipping
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
        
        # Update EMA
        if self.use_ema:
            self.ema.update()
        
        # Update learning rate
        self.scheduler.step()
        
        # Calculate metrics
        _, preds = torch.max(outputs, 1)
        
        # For mixup, use original labels for accuracy
        if 'labels_a' in locals():
            accuracy = (lam * (preds == labels_a).float() + 
                       (1 - lam) * (preds == labels_b).float()).mean()
        else:
            accuracy = (preds == labels).float().mean()
        
        # Top-5 accuracy
        _, top5_preds = outputs.topk(5, dim=1, largest=True, sorted=True)
        if 'labels_a' not in locals():
            top5_correct = top5_preds.eq(labels.view(-1, 1).expand_as(top5_preds))
            top5_accuracy = top5_correct.any(dim=1).float().mean()
        else:
            top5_accuracy = 0.0  # Skip for mixup
        
        return {
            'loss': loss.item(),
            'accuracy': accuracy.item(),
            'top5_accuracy': top5_accuracy.item() if top5_accuracy != 0.0 else 0.0,
            'lr': self.optimizer.param_groups[0]['lr']
        }
    
    def _mixup_data(self, x: Tensor, y: Tensor, alpha: float = 0.2):
        """Mixup augmentation"""
        lam = np.random.beta(alpha, alpha) if alpha > 0 else 1
        batch_size = x.size(0)
        index = torch.randperm(batch_size).to(self.device)
        
        mixed_x = lam * x + (1 - lam) * x[index]
        y_a, y_b = y, y[index]
        
        return mixed_x, y_a, y_b, lam
    
    def predict(self, images: Tensor, return_probs: bool = False) -> Tensor:
        """
        Run inference on images
        
        Args:
            images: Batch of images
            return_probs: Return probabilities instead of class indices
            
        Returns:
            Predictions (class indices or probabilities)
        """
        # Use EMA model for prediction if available
        if self.use_ema:
            with self.ema.average_parameters():
                self.model.eval()
                images = images.to(self.device)
                
                with torch.no_grad():
                    if self.use_mixed_precision:
                        with autocast():
                            outputs = self.model(images)
                    else:
                        outputs = self.model(images)
        else:
            self.model.eval()
            images = images.to(self.device)
            
            with torch.no_grad():
                if self.use_mixed_precision:
                    with autocast():
                        outputs = self.model(images)
                else:
                    outputs = self.model(images)
        
        if return_probs:
            return F.softmax(outputs, dim=1)
        else:
            _, preds = torch.max(outputs, 1)
            return preds
    
    def save_checkpoint(self, path: str, metrics: Dict = None):
        """Save model checkpoint"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'scaler_state_dict': self.scaler.state_dict(),
            'config': self.config,
            'current_epoch': self.current_epoch,
            'metrics': metrics
        }
        
        if self.use_ema:
            checkpoint['ema_state_dict'] = self.ema.state_dict()
        
        torch.save(checkpoint, path)
        logger.info(f"Saved EfficientNet-B0 checkpoint to {path}")
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        if self.use_ema and 'ema_state_dict' in checkpoint:
            self.ema.load_state_dict(checkpoint['ema_state_dict'])
        
        self.current_epoch = checkpoint.get('current_epoch', 0)
        logger.info(f"Loaded EfficientNet-B0 checkpoint from {path}")
        if checkpoint.get('metrics'):
            logger.info(f"Checkpoint metrics: {checkpoint['metrics']}")


class EnsembleClassifier(BaseClassifier):
    """
    Ensemble of multiple classifiers for improved performance
    """
    
    def __init__(self, models: List[BaseClassifier], weights: Optional[List[float]] = None):
        """
        Initialize ensemble classifier
        
        Args:
            models: List of classifier models
            weights: Optional weights for each model's predictions
        """
        self.models = models
        self.weights = weights or [1.0 / len(models)] * len(models)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        assert len(self.models) == len(self.weights), "Number of models and weights must match"
        assert abs(sum(self.weights) - 1.0) < 1e-6, "Weights must sum to 1"
        
        logger.info(f"Initialized ensemble with {len(models)} models")
    
    def train_step(self, images: Tensor, labels: Tensor) -> Dict:
        """Ensemble doesn't train - individual models should be trained separately"""
        raise NotImplementedError("Train individual models separately")
    
    def predict(self, images: Tensor, return_probs: bool = False) -> Tensor:
        """
        Run ensemble inference on images
        
        Args:
            images: Batch of images
            return_probs: Return probabilities instead of class indices
            
        Returns:
            Ensemble predictions
        """
        all_probs = []
        
        for model in self.models:
            probs = model.predict(images, return_probs=True)
            all_probs.append(probs)
        
        # Weighted average of probabilities
        ensemble_probs = sum(w * p for w, p in zip(self.weights, all_probs))
        
        if return_probs:
            return ensemble_probs
        else:
            _, preds = torch.max(ensemble_probs, 1)
            return preds
    
    def save_checkpoint(self, path: str, metrics: Dict = None):
        """Save ensemble configuration"""
        checkpoint = {
            'weights': self.weights,
            'num_models': len(self.models),
            'metrics': metrics
        }
        torch.save(checkpoint, path)
        logger.info(f"Saved ensemble configuration to {path}")
    
    def load_checkpoint(self, path: str):
        """Load ensemble configuration"""
        checkpoint = torch.load(path)
        self.weights = checkpoint['weights']
        logger.info(f"Loaded ensemble configuration from {path}")


def create_classifier(model_type: str, config: Dict) -> BaseClassifier:
    """
    Factory function to create classifier
    
    Args:
        model_type: Type of classifier ('resnet50', 'efficientnet_b0')
        config: Configuration dictionary
        
    Returns:
        Classifier instance
    """
    classifiers = {
        'resnet50': ResNet50Classifier,
        'efficientnet_b0': EfficientNetB0Classifier,
    }
    
    if model_type not in classifiers:
        raise ValueError(f"Unknown classifier type: {model_type}")
    
    return classifiers[model_type](config)


if __name__ == "__main__":
    # Example usage
    logger.info("Testing classification models...")
    
    # Test ResNet50
    resnet_config = {
        'num_classes': 100,
        'pretrained': True,
        'freeze_backbone': True,
        'dropout_rate': 0.2,
        'learning_rate': 0.001,
        'use_mixed_precision': True
    }
    resnet_classifier = create_classifier('resnet50', resnet_config)
    logger.info("ResNet50 classifier initialized successfully")
    
    # Test EfficientNet-B0
    efficientnet_config = {
        'num_classes': 100,
        'pretrained': True,
        'drop_rate': 0.2,
        'drop_path_rate': 0.2,
        'use_mixed_precision': True,
        'use_ema': True
    }
    efficientnet_classifier = create_classifier('efficientnet_b0', efficientnet_config)
    logger.info("EfficientNet-B0 classifier initialized successfully")
    
    # Test with dummy data
    dummy_images = torch.randn(4, 3, 224, 224)
    dummy_labels = torch.randint(0, 100, (4,))
    
    # Test training step
    resnet_metrics = resnet_classifier.train_step(dummy_images, dummy_labels)
    logger.info(f"ResNet50 training metrics: {resnet_metrics}")
    
    efficientnet_metrics = efficientnet_classifier.train_step(dummy_images, dummy_labels)
    logger.info(f"EfficientNet-B0 training metrics: {efficientnet_metrics}")
    
    # Test prediction
    resnet_preds = resnet_classifier.predict(dummy_images)
    logger.info(f"ResNet50 predictions shape: {resnet_preds.shape}")
    
    efficientnet_preds = efficientnet_classifier.predict(dummy_images)
    logger.info(f"EfficientNet-B0 predictions shape: {efficientnet_preds.shape}")
