"""
Detection Models Implementation
MSc Dissertation: Fishing Activity Monitoring
Implements YOLOv8, Faster R-CNN, and DETR for fish detection
Author: [Your Name]
Date: 2024
"""

import torch
import torch.nn as nn
from torch import Tensor
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
from pathlib import Path
import logging
import yaml
from abc import ABC, abstractmethod

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BaseDetector(ABC):
    """Abstract base class for detection models"""
    
    @abstractmethod
    def __init__(self, config: Dict):
        """Initialize detector with configuration"""
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        
    @abstractmethod
    def train_step(self, images: List[Tensor], targets: List[Dict]) -> Dict:
        """Single training step"""
        pass
    
    @abstractmethod
    def predict(self, images: List[Tensor]) -> List[Dict]:
        """Inference on images"""
        pass
    
    @abstractmethod
    def save_checkpoint(self, path: str):
        """Save model checkpoint"""
        pass
    
    @abstractmethod
    def load_checkpoint(self, path: str):
        """Load model checkpoint"""
        pass
    
    def evaluate(self, dataloader) -> Dict:
        """Evaluate model on validation/test set"""
        self.model.eval()
        results = []
        
        with torch.no_grad():
            for images, targets in dataloader:
                images = [img.to(self.device) for img in images]
                outputs = self.predict(images)
                results.append((outputs, targets))
        
        return self._compute_metrics(results)
    
    def _compute_metrics(self, results: List) -> Dict:
        """Compute detection metrics"""
        # This would integrate with COCO evaluation tools
        # Placeholder for actual implementation
        return {
            'mAP_50': 0.0,
            'mAP_50_95': 0.0,
            'precision': 0.0,
            'recall': 0.0
        }


class YOLOv8Detector(BaseDetector):
    """
    YOLOv8 implementation for fish detection
    Uses Ultralytics YOLOv8 framework
    """
    
    def __init__(self, config: Dict):
        """
        Initialize YOLOv8 detector
        
        Args:
            config: Configuration dictionary containing:
                - model_size: 'n', 's', 'm', 'l', 'x'
                - num_classes: Number of fish species
                - pretrained: Use pretrained weights
                - conf_threshold: Confidence threshold
                - iou_threshold: NMS IoU threshold
        """
        super().__init__(config)
        
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError("Please install ultralytics: pip install ultralytics")
        
        # Model configuration
        self.model_size = config.get('model_size', 's')
        self.num_classes = config.get('num_classes', 100)
        self.conf_threshold = config.get('conf_threshold', 0.25)
        self.iou_threshold = config.get('iou_threshold', 0.45)
        
        # Initialize model
        if config.get('pretrained', True):
            self.model = YOLO(f'yolov8{self.model_size}.pt')
        else:
            # Custom configuration
            self.model = YOLO(f'yolov8{self.model_size}.yaml')
            self.model.model.model[-1].nc = self.num_classes  # Update number of classes
        
        # Training hyperparameters
        self.hyperparameters = {
            'epochs': config.get('epochs', 100),
            'batch': config.get('batch_size', 16),
            'imgsz': config.get('image_size', 640),
            'lr0': config.get('learning_rate', 0.01),
            'lrf': config.get('lr_final', 0.01),
            'momentum': config.get('momentum', 0.937),
            'weight_decay': config.get('weight_decay', 0.0005),
            'warmup_epochs': config.get('warmup_epochs', 3),
            'warmup_momentum': config.get('warmup_momentum', 0.8),
            'warmup_bias_lr': config.get('warmup_bias_lr', 0.1),
            'box': config.get('box_loss_weight', 0.05),
            'cls': config.get('cls_loss_weight', 0.5),
            'dfl': config.get('dfl_loss_weight', 1.5),
            'mosaic': config.get('mosaic', 1.0),
            'mixup': config.get('mixup', 0.0),
            'copy_paste': config.get('copy_paste', 0.0),
            'degrees': config.get('degrees', 0.0),
            'translate': config.get('translate', 0.1),
            'scale': config.get('scale', 0.5),
            'shear': config.get('shear', 0.0),
            'perspective': config.get('perspective', 0.0),
            'flipud': config.get('flipud', 0.0),
            'fliplr': config.get('fliplr', 0.5),
            'hsv_h': config.get('hsv_h', 0.015),
            'hsv_s': config.get('hsv_s', 0.7),
            'hsv_v': config.get('hsv_v', 0.4),
        }
        
        logger.info(f"Initialized YOLOv8{self.model_size} with {self.num_classes} classes")
        
    def train(self, data_yaml_path: str, **kwargs):
        """
        Train YOLOv8 model
        
        Args:
            data_yaml_path: Path to data configuration YAML
            **kwargs: Additional training arguments
        """
        # Merge with default hyperparameters
        train_args = {**self.hyperparameters, **kwargs}
        
        # Train model
        results = self.model.train(data=data_yaml_path, **train_args)
        
        return results
    
    def train_step(self, images: List[Tensor], targets: List[Dict]) -> Dict:
        """Single training step (for custom training loop)"""
        # YOLOv8 handles training internally
        # This method is for compatibility with base class
        raise NotImplementedError("Use train() method for YOLOv8")
    
    def predict(self, images: List[Tensor]) -> List[Dict]:
        """
        Run inference on images
        
        Args:
            images: List of image tensors
            
        Returns:
            List of detection dictionaries
        """
        results = self.model.predict(
            source=images,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device
        )
        
        detections = []
        for r in results:
            boxes = r.boxes
            if boxes is not None:
                detection = {
                    'boxes': boxes.xyxy.cpu(),
                    'scores': boxes.conf.cpu(),
                    'labels': boxes.cls.cpu().int(),
                }
            else:
                detection = {
                    'boxes': torch.empty((0, 4)),
                    'scores': torch.empty(0),
                    'labels': torch.empty(0, dtype=torch.int)
                }
            detections.append(detection)
        
        return detections
    
    def save_checkpoint(self, path: str):
        """Save model checkpoint"""
        self.model.save(path)
        logger.info(f"Saved YOLOv8 checkpoint to {path}")
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint"""
        self.model = YOLO(path)
        logger.info(f"Loaded YOLOv8 checkpoint from {path}")
    
    def export(self, format: str = 'onnx', **kwargs):
        """Export model to different formats"""
        self.model.export(format=format, **kwargs)


class FasterRCNNDetector(BaseDetector):
    """
    Faster R-CNN implementation for fish detection
    Uses torchvision's implementation
    """
    
    def __init__(self, config: Dict):
        """
        Initialize Faster R-CNN detector
        
        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        
        import torchvision
        from torchvision.models.detection import FasterRCNN
        from torchvision.models.detection.rpn import AnchorGenerator
        from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
        
        self.num_classes = config.get('num_classes', 100)
        self.backbone_name = config.get('backbone', 'resnet50')
        self.pretrained = config.get('pretrained', True)
        
        # Create backbone
        if self.pretrained:
            # Use pretrained Faster R-CNN and modify
            self.model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
                pretrained=True
            )
            
            # Replace the classifier head
            in_features = self.model.roi_heads.box_predictor.cls_score.in_features
            self.model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
                in_features, 
                self.num_classes + 1  # +1 for background
            )
        else:
            # Build from scratch
            backbone = resnet_fpn_backbone(
                self.backbone_name,
                pretrained=False,
                trainable_layers=5
            )
            
            # RPN anchor generator
            anchor_generator = AnchorGenerator(
                sizes=((32,), (64,), (128,), (256,), (512,)),
                aspect_ratios=((0.5, 1.0, 2.0),) * 5
            )
            
            # ROI pooler
            roi_pooler = torchvision.ops.MultiScaleRoIAlign(
                featmap_names=['0', '1', '2', '3'],
                output_size=7,
                sampling_ratio=2
            )
            
            # Create model
            self.model = FasterRCNN(
                backbone,
                num_classes=self.num_classes + 1,
                rpn_anchor_generator=anchor_generator,
                box_roi_pool=roi_pooler,
                rpn_pre_nms_top_n_train=2000,
                rpn_pre_nms_top_n_test=1000,
                rpn_post_nms_top_n_train=2000,
                rpn_post_nms_top_n_test=1000,
                rpn_nms_thresh=0.7,
                rpn_fg_iou_thresh=0.7,
                rpn_bg_iou_thresh=0.3,
                rpn_batch_size_per_image=256,
                rpn_positive_fraction=0.5,
                box_score_thresh=config.get('conf_threshold', 0.05),
                box_nms_thresh=config.get('iou_threshold', 0.5),
                box_detections_per_img=100,
                box_fg_iou_thresh=0.5,
                box_bg_iou_thresh=0.5,
                box_batch_size_per_image=512,
                box_positive_fraction=0.25
            )
        
        self.model.to(self.device)
        
        # Optimizer
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.SGD(
            params,
            lr=config.get('learning_rate', 0.005),
            momentum=config.get('momentum', 0.9),
            weight_decay=config.get('weight_decay', 0.0005)
        )
        
        # Learning rate scheduler
        self.lr_scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=config.get('lr_step_size', 3),
            gamma=config.get('lr_gamma', 0.1)
        )
        
        logger.info(f"Initialized Faster R-CNN with {self.backbone_name} backbone")
    
    def train_step(self, images: List[Tensor], targets: List[Dict]) -> Dict:
        """
        Single training step
        
        Args:
            images: List of image tensors
            targets: List of target dictionaries
            
        Returns:
            Dictionary of losses
        """
        self.model.train()
        
        # Move to device
        images = [img.to(self.device) for img in images]
        targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]
        
        # Forward pass
        loss_dict = self.model(images, targets)
        
        # Calculate total loss
        losses = sum(loss for loss in loss_dict.values())
        
        # Backward pass
        self.optimizer.zero_grad()
        losses.backward()
        self.optimizer.step()
        
        return {
            'total_loss': losses.item(),
            **{k: v.item() for k, v in loss_dict.items()}
        }
    
    def predict(self, images: List[Tensor]) -> List[Dict]:
        """
        Run inference on images
        
        Args:
            images: List of image tensors
            
        Returns:
            List of detection dictionaries
        """
        self.model.eval()
        
        # Move to device
        images = [img.to(self.device) for img in images]
        
        with torch.no_grad():
            predictions = self.model(images)
        
        # Move to CPU
        detections = []
        for pred in predictions:
            detection = {
                'boxes': pred['boxes'].cpu(),
                'scores': pred['scores'].cpu(),
                'labels': pred['labels'].cpu()
            }
            detections.append(detection)
        
        return detections
    
    def save_checkpoint(self, path: str):
        """Save model checkpoint"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'lr_scheduler_state_dict': self.lr_scheduler.state_dict(),
            'config': self.config
        }
        torch.save(checkpoint, path)
        logger.info(f"Saved Faster R-CNN checkpoint to {path}")
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.lr_scheduler.load_state_dict(checkpoint['lr_scheduler_state_dict'])
        logger.info(f"Loaded Faster R-CNN checkpoint from {path}")


class DETRDetector(BaseDetector):
    """
    DETR (Detection Transformer) implementation for fish detection
    Uses Facebook's DETR implementation
    """
    
    def __init__(self, config: Dict):
        """
        Initialize DETR detector
        
        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        
        # Try to import DETR
        try:
            from transformers import DetrForObjectDetection, DetrImageProcessor
            self.use_huggingface = True
        except ImportError:
            logger.warning("transformers not installed, using custom implementation")
            self.use_huggingface = False
        
        self.num_classes = config.get('num_classes', 100)
        self.num_queries = config.get('num_queries', 100)
        self.hidden_dim = config.get('hidden_dim', 256)
        self.nheads = config.get('nheads', 8)
        self.num_encoder_layers = config.get('num_encoder_layers', 6)
        self.num_decoder_layers = config.get('num_decoder_layers', 6)
        
        if self.use_huggingface:
            # Use HuggingFace implementation
            if config.get('pretrained', True):
                self.model = DetrForObjectDetection.from_pretrained(
                    'facebook/detr-resnet-50',
                    num_labels=self.num_classes,
                    num_queries=self.num_queries
                )
                self.processor = DetrImageProcessor.from_pretrained('facebook/detr-resnet-50')
            else:
                from transformers import DetrConfig
                detr_config = DetrConfig(
                    num_labels=self.num_classes,
                    num_queries=self.num_queries,
                    d_model=self.hidden_dim,
                    encoder_attention_heads=self.nheads,
                    decoder_attention_heads=self.nheads,
                    encoder_layers=self.num_encoder_layers,
                    decoder_layers=self.num_decoder_layers,
                )
                self.model = DetrForObjectDetection(detr_config)
        else:
            # Custom implementation
            self.model = self._build_custom_detr()
        
        self.model.to(self.device)
        
        # Optimizer
        param_dicts = [
            {
                "params": [p for n, p in self.model.named_parameters() 
                          if "backbone" not in n and p.requires_grad]
            },
            {
                "params": [p for n, p in self.model.named_parameters() 
                          if "backbone" in n and p.requires_grad],
                "lr": config.get('backbone_lr', 1e-5),
            }
        ]
        
        self.optimizer = torch.optim.AdamW(
            param_dicts,
            lr=config.get('learning_rate', 1e-4),
            weight_decay=config.get('weight_decay', 1e-4)
        )
        
        # Learning rate scheduler
        self.lr_scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=config.get('lr_step_size', 100),
            gamma=config.get('lr_gamma', 0.1)
        )
        
        # Loss coefficients
        self.loss_weights = {
            'loss_ce': config.get('ce_loss_coef', 1),
            'loss_bbox': config.get('bbox_loss_coef', 5),
            'loss_giou': config.get('giou_loss_coef', 2)
        }
        
        logger.info(f"Initialized DETR with {self.num_queries} queries")
    
    def _build_custom_detr(self) -> nn.Module:
        """Build custom DETR model"""
        # Simplified DETR architecture
        class SimpleDETR(nn.Module):
            def __init__(self, num_classes, hidden_dim, nheads, 
                        num_encoder_layers, num_decoder_layers, num_queries):
                super().__init__()
                
                # Backbone (ResNet50)
                import torchvision
                backbone = torchvision.models.resnet50(pretrained=True)
                self.backbone = nn.Sequential(*list(backbone.children())[:-2])
                
                # Transformer
                self.transformer = nn.Transformer(
                    d_model=hidden_dim,
                    nhead=nheads,
                    num_encoder_layers=num_encoder_layers,
                    num_decoder_layers=num_decoder_layers,
                    dim_feedforward=2048,
                    dropout=0.1,
                    activation='relu'
                )
                
                # Prediction heads
                self.class_embed = nn.Linear(hidden_dim, num_classes + 1)  # +1 for no object
                self.bbox_embed = nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, 4)
                )
                
                # Positional encoding
                self.query_embed = nn.Embedding(num_queries, hidden_dim)
                self.input_proj = nn.Conv2d(2048, hidden_dim, kernel_size=1)
                
            def forward(self, images, targets=None):
                # Extract features
                features = self.backbone(images)
                
                # Project features
                src = self.input_proj(features)
                batch_size, c, h, w = src.shape
                src = src.flatten(2).permute(2, 0, 1)
                
                # Query embeddings
                query_embed = self.query_embed.weight.unsqueeze(1).repeat(1, batch_size, 1)
                
                # Transformer
                hs = self.transformer(src, query_embed)
                
                # Predictions
                outputs_class = self.class_embed(hs)
                outputs_coord = self.bbox_embed(hs).sigmoid()
                
                out = {
                    'pred_logits': outputs_class[-1],
                    'pred_boxes': outputs_coord[-1]
                }
                
                if targets is not None:
                    # Calculate losses (simplified)
                    losses = self._calculate_losses(out, targets)
                    return losses
                
                return out
            
            def _calculate_losses(self, outputs, targets):
                # Simplified loss calculation
                # In practice, use Hungarian matching
                losses = {}
                losses['loss_ce'] = nn.functional.cross_entropy(
                    outputs['pred_logits'].flatten(0, 1),
                    torch.cat([t['labels'] for t in targets])
                )
                losses['loss_bbox'] = nn.functional.l1_loss(
                    outputs['pred_boxes'].flatten(0, 1),
                    torch.cat([t['boxes'] for t in targets])
                )
                return losses
        
        return SimpleDETR(
            self.num_classes,
            self.hidden_dim,
            self.nheads,
            self.num_encoder_layers,
            self.num_decoder_layers,
            self.num_queries
        )
    
    def train_step(self, images: List[Tensor], targets: List[Dict]) -> Dict:
        """
        Single training step
        
        Args:
            images: List of image tensors
            targets: List of target dictionaries
            
        Returns:
            Dictionary of losses
        """
        self.model.train()
        
        # Move to device
        images = torch.stack(images).to(self.device)
        targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]
        
        if self.use_huggingface:
            # HuggingFace forward pass
            outputs = self.model(pixel_values=images, labels=targets)
            losses = outputs.loss
            loss_dict = {
                'loss_ce': outputs.loss_dict.get('loss_ce', 0),
                'loss_bbox': outputs.loss_dict.get('loss_bbox', 0),
                'loss_giou': outputs.loss_dict.get('loss_giou', 0)
            }
        else:
            # Custom forward pass
            loss_dict = self.model(images, targets)
            losses = sum(self.loss_weights[k] * v 
                        for k, v in loss_dict.items() 
                        if k in self.loss_weights)
        
        # Backward pass
        self.optimizer.zero_grad()
        losses.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.1)
        self.optimizer.step()
        
        return {
            'total_loss': losses.item(),
            **{k: v.item() if torch.is_tensor(v) else v for k, v in loss_dict.items()}
        }
    
    def predict(self, images: List[Tensor]) -> List[Dict]:
        """
        Run inference on images
        
        Args:
            images: List of image tensors
            
        Returns:
            List of detection dictionaries
        """
        self.model.eval()
        
        # Move to device
        images = torch.stack(images).to(self.device)
        
        with torch.no_grad():
            if self.use_huggingface:
                outputs = self.model(pixel_values=images)
                pred_logits = outputs.logits
                pred_boxes = outputs.pred_boxes
            else:
                outputs = self.model(images)
                pred_logits = outputs['pred_logits']
                pred_boxes = outputs['pred_boxes']
        
        # Post-process predictions
        batch_size = pred_logits.shape[0]
        detections = []
        
        for i in range(batch_size):
            # Get predictions for this image
            logits = pred_logits[i]
            boxes = pred_boxes[i]
            
            # Apply softmax to get probabilities
            probs = torch.softmax(logits, dim=-1)
            
            # Get scores and labels (excluding no-object class)
            scores, labels = probs[:, :-1].max(dim=-1)
            
            # Filter by confidence threshold
            keep = scores > self.config.get('conf_threshold', 0.5)
            
            detection = {
                'boxes': boxes[keep].cpu(),
                'scores': scores[keep].cpu(),
                'labels': labels[keep].cpu()
            }
            detections.append(detection)
        
        return detections
    
    def save_checkpoint(self, path: str):
        """Save model checkpoint"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'lr_scheduler_state_dict': self.lr_scheduler.state_dict(),
            'config': self.config
        }
        torch.save(checkpoint, path)
        logger.info(f"Saved DETR checkpoint to {path}")
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.lr_scheduler.load_state_dict(checkpoint['lr_scheduler_state_dict'])
        logger.info(f"Loaded DETR checkpoint from {path}")


def create_detector(model_type: str, config: Dict) -> BaseDetector:
    """
    Factory function to create detector
    
    Args:
        model_type: Type of detector ('yolov8', 'faster_rcnn', 'detr')
        config: Configuration dictionary
        
    Returns:
        Detector instance
    """
    detectors = {
        'yolov8': YOLOv8Detector,
        'faster_rcnn': FasterRCNNDetector,
        'detr': DETRDetector
    }
    
    if model_type not in detectors:
        raise ValueError(f"Unknown detector type: {model_type}")
    
    return detectors[model_type](config)


if __name__ == "__main__":
    # Example usage
    logger.info("Testing detection models...")
    
    # Test YOLOv8
    yolo_config = {
        'model_size': 's',
        'num_classes': 100,
        'conf_threshold': 0.25,
        'iou_threshold': 0.45
    }
    yolo_detector = create_detector('yolov8', yolo_config)
    logger.info("YOLOv8 initialized successfully")
    
    # Test Faster R-CNN
    frcnn_config = {
        'num_classes': 100,
        'backbone': 'resnet50',
        'pretrained': True
    }
    frcnn_detector = create_detector('faster_rcnn', frcnn_config)
    logger.info("Faster R-CNN initialized successfully")
    
    # Test DETR
    detr_config = {
        'num_classes': 100,
        'num_queries': 100,
        'pretrained': True
    }
    detr_detector = create_detector('detr', detr_config)
    logger.info("DETR initialized successfully")
