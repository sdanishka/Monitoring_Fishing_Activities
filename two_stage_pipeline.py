"""
Two-Stage Pipeline Integration
MSc Dissertation: Fishing Activity Monitoring
Integrates detection and classification models for complete fish monitoring
Author: [Your Name]
Date: 2024
"""

import torch
import torch.nn as nn
from torch import Tensor
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Union
import cv2
from PIL import Image
import time
from pathlib import Path
import logging
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """Data class for detection results"""
    bbox: List[float]  # [x1, y1, x2, y2]
    confidence: float
    class_id: int
    class_name: Optional[str] = None


@dataclass
class Classification:
    """Data class for classification results"""
    species_id: int
    species_name: str
    confidence: float
    top5_predictions: Optional[Dict[str, float]] = None


@dataclass
class FishPrediction:
    """Combined prediction result"""
    detection: Detection
    classification: Classification
    crop_image: Optional[np.ndarray] = None
    processing_time: Optional[float] = None


class TwoStagePipeline:
    """
    Two-stage pipeline combining detection and classification
    Optimized for real-time inference and batch processing
    """
    
    def __init__(
        self,
        detector,
        classifier,
        config: Optional[Dict] = None
    ):
        """
        Initialize two-stage pipeline
        
        Args:
            detector: Detection model instance
            classifier: Classification model instance
            config: Pipeline configuration
        """
        self.detector = detector
        self.classifier = classifier
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Configuration
        default_config = {
            'detection_threshold': 0.5,
            'classification_threshold': 0.3,
            'nms_threshold': 0.4,
            'max_detections': 100,
            'crop_padding': 0.1,
            'batch_size': 32,
            'num_workers': 4,
            'return_crops': False,
            'species_mapping': self._get_default_species_mapping(),
            'use_gpu': torch.cuda.is_available(),
            'optimize_memory': True,
            'parallel_classification': True
        }
        
        self.config = {**default_config, **(config or {})}
        
        # Performance tracking
        self.performance_stats = {
            'total_images': 0,
            'total_detections': 0,
            'total_classifications': 0,
            'avg_detection_time': 0,
            'avg_classification_time': 0,
            'avg_total_time': 0
        }
        
        # Image preprocessing for classification
        from torchvision import transforms
        self.classification_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        logger.info("Initialized two-stage pipeline")
        logger.info(f"Detection threshold: {self.config['detection_threshold']}")
        logger.info(f"Classification threshold: {self.config['classification_threshold']}")
    
    def _get_default_species_mapping(self) -> Dict[int, str]:
        """Get default species ID to name mapping"""
        # This would be loaded from a configuration file in practice
        species_names = [
            "Tuna", "Salmon", "Cod", "Mackerel", "Sardine",
            "Anchovy", "Herring", "Trout", "Bass", "Snapper",
            "Grouper", "Mahi-mahi", "Swordfish", "Marlin", "Halibut",
            # ... add all 100 species
        ]
        return {i: name for i, name in enumerate(species_names)}
    
    def process_image(
        self,
        image: Union[np.ndarray, torch.Tensor, str, Path],
        return_visualization: bool = False
    ) -> Tuple[List[FishPrediction], Optional[np.ndarray]]:
        """
        Process single image through pipeline
        
        Args:
            image: Input image (numpy array, tensor, or path)
            return_visualization: Return annotated image
            
        Returns:
            List of fish predictions and optional visualization
        """
        start_time = time.time()
        
        # Load and preprocess image
        image_np = self._load_image(image)
        image_tensor = self._preprocess_for_detection(image_np)
        
        # Stage 1: Detection
        detection_start = time.time()
        detections = self._run_detection(image_tensor)
        detection_time = time.time() - detection_start
        
        # Apply NMS
        filtered_detections = self._apply_nms(detections)
        
        # Stage 2: Classification
        classification_start = time.time()
        predictions = self._classify_detections(image_np, filtered_detections)
        classification_time = time.time() - classification_start
        
        # Update statistics
        total_time = time.time() - start_time
        self._update_stats(detection_time, classification_time, total_time, len(predictions))
        
        # Visualization
        visualization = None
        if return_visualization:
            visualization = self._create_visualization(image_np, predictions)
        
        return predictions, visualization
    
    def process_batch(
        self,
        images: List[Union[np.ndarray, torch.Tensor, str, Path]],
        return_visualizations: bool = False
    ) -> Tuple[List[List[FishPrediction]], Optional[List[np.ndarray]]]:
        """
        Process batch of images through pipeline
        
        Args:
            images: List of input images
            return_visualizations: Return annotated images
            
        Returns:
            List of predictions per image and optional visualizations
        """
        batch_predictions = []
        batch_visualizations = [] if return_visualizations else None
        
        for image in images:
            predictions, viz = self.process_image(image, return_visualizations)
            batch_predictions.append(predictions)
            if return_visualizations:
                batch_visualizations.append(viz)
        
        return batch_predictions, batch_visualizations
    
    def _load_image(self, image: Union[np.ndarray, torch.Tensor, str, Path]) -> np.ndarray:
        """Load and convert image to numpy array"""
        if isinstance(image, (str, Path)):
            image_np = cv2.imread(str(image))
            image_np = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
        elif isinstance(image, torch.Tensor):
            if image.dim() == 4:
                image = image.squeeze(0)
            if image.dim() == 3 and image.shape[0] == 3:
                image = image.permute(1, 2, 0)
            image_np = image.cpu().numpy()
            if image_np.max() <= 1.0:
                image_np = (image_np * 255).astype(np.uint8)
        elif isinstance(image, np.ndarray):
            image_np = image.copy()
        else:
            raise ValueError(f"Unsupported image type: {type(image)}")
        
        return image_np
    
    def _preprocess_for_detection(self, image: np.ndarray) -> torch.Tensor:
        """Preprocess image for detection model"""
        # Resize to detection input size
        target_size = (640, 640)
        resized = cv2.resize(image, target_size)
        
        # Convert to tensor
        tensor = torch.from_numpy(resized).float().permute(2, 0, 1) / 255.0
        
        # Normalize
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        tensor = (tensor - mean) / std
        
        # Add batch dimension
        tensor = tensor.unsqueeze(0)
        
        return tensor
    
    def _run_detection(self, image_tensor: torch.Tensor) -> List[Detection]:
        """Run detection model on image"""
        # Get predictions from detector
        detection_output = self.detector.predict([image_tensor])[0]
        
        # Parse detections
        detections = []
        for i in range(len(detection_output['boxes'])):
            if detection_output['scores'][i] >= self.config['detection_threshold']:
                detection = Detection(
                    bbox=detection_output['boxes'][i].cpu().numpy().tolist(),
                    confidence=detection_output['scores'][i].cpu().item(),
                    class_id=detection_output['labels'][i].cpu().item(),
                    class_name=f"Fish_{detection_output['labels'][i].cpu().item()}"
                )
                detections.append(detection)
        
        return detections
    
    def _apply_nms(self, detections: List[Detection]) -> List[Detection]:
        """Apply Non-Maximum Suppression to filter overlapping detections"""
        if not detections:
            return detections
        
        # Convert to tensors
        boxes = torch.tensor([d.bbox for d in detections])
        scores = torch.tensor([d.confidence for d in detections])
        
        # Apply NMS
        from torchvision.ops import nms
        keep_indices = nms(boxes, scores, self.config['nms_threshold'])
        
        # Filter detections
        filtered = [detections[i] for i in keep_indices]
        
        # Limit maximum detections
        if len(filtered) > self.config['max_detections']:
            filtered = filtered[:self.config['max_detections']]
        
        return filtered
    
    def _extract_crop(
        self,
        image: np.ndarray,
        bbox: List[float],
        padding: float = 0.1
    ) -> np.ndarray:
        """Extract crop from image with padding"""
        h, w = image.shape[:2]
        x1, y1, x2, y2 = bbox
        
        # Add padding
        pad_w = (x2 - x1) * padding
        pad_h = (y2 - y1) * padding
        
        x1 = max(0, int(x1 - pad_w))
        y1 = max(0, int(y1 - pad_h))
        x2 = min(w, int(x2 + pad_w))
        y2 = min(h, int(y2 + pad_h))
        
        # Extract crop
        crop = image[y1:y2, x1:x2]
        
        return crop
    
    def _classify_detections(
        self,
        image: np.ndarray,
        detections: List[Detection]
    ) -> List[FishPrediction]:
        """Classify all detections"""
        if not detections:
            return []
        
        predictions = []
        
        if self.config['parallel_classification'] and len(detections) > 1:
            # Batch classification for efficiency
            crops = []
            for detection in detections:
                crop = self._extract_crop(
                    image,
                    detection.bbox,
                    self.config['crop_padding']
                )
                # Preprocess for classification
                crop_pil = Image.fromarray(crop)
                crop_tensor = self.classification_transform(crop_pil)
                crops.append(crop_tensor)
            
            # Stack crops into batch
            batch = torch.stack(crops)
            
            # Run batch classification
            with torch.no_grad():
                probs = self.classifier.predict(batch, return_probs=True)
            
            # Process results
            for i, detection in enumerate(detections):
                classification = self._process_classification_output(probs[i])
                
                prediction = FishPrediction(
                    detection=detection,
                    classification=classification,
                    crop_image=crops[i].cpu().numpy() if self.config['return_crops'] else None
                )
                predictions.append(prediction)
        else:
            # Sequential classification
            for detection in detections:
                crop = self._extract_crop(
                    image,
                    detection.bbox,
                    self.config['crop_padding']
                )
                
                # Classify crop
                classification = self._classify_single_crop(crop)
                
                prediction = FishPrediction(
                    detection=detection,
                    classification=classification,
                    crop_image=crop if self.config['return_crops'] else None
                )
                predictions.append(prediction)
        
        return predictions
    
    def _classify_single_crop(self, crop: np.ndarray) -> Classification:
        """Classify single crop"""
        # Preprocess
        crop_pil = Image.fromarray(crop)
        crop_tensor = self.classification_transform(crop_pil).unsqueeze(0)
        
        # Run classification
        with torch.no_grad():
            probs = self.classifier.predict(crop_tensor, return_probs=True)
        
        return self._process_classification_output(probs[0])
    
    def _process_classification_output(self, probs: torch.Tensor) -> Classification:
        """Process classifier output into Classification object"""
        # Get top prediction
        top_prob, top_idx = probs.max(dim=0)
        
        # Get top-5 predictions
        top5_probs, top5_indices = probs.topk(5, dim=0)
        
        top5_dict = {
            self.config['species_mapping'].get(idx.item(), f"Species_{idx.item()}"): 
            prob.item()
            for prob, idx in zip(top5_probs, top5_indices)
        }
        
        classification = Classification(
            species_id=top_idx.item(),
            species_name=self.config['species_mapping'].get(
                top_idx.item(),
                f"Species_{top_idx.item()}"
            ),
            confidence=top_prob.item(),
            top5_predictions=top5_dict
        )
        
        return classification
    
    def _create_visualization(
        self,
        image: np.ndarray,
        predictions: List[FishPrediction]
    ) -> np.ndarray:
        """Create annotated visualization"""
        viz = image.copy()
        
        # Define colors for different confidence levels
        def get_color(confidence):
            if confidence > 0.8:
                return (0, 255, 0)  # Green
            elif confidence > 0.5:
                return (255, 255, 0)  # Yellow
            else:
                return (255, 0, 0)  # Red
        
        # Draw predictions
        for pred in predictions:
            # Get combined confidence
            combined_conf = pred.detection.confidence * pred.classification.confidence
            color = get_color(combined_conf)
            
            # Draw bounding box
            x1, y1, x2, y2 = [int(x) for x in pred.detection.bbox]
            cv2.rectangle(viz, (x1, y1), (x2, y2), color, 2)
            
            # Create label
            label = f"{pred.classification.species_name}: {combined_conf:.2f}"
            
            # Draw label background
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            cv2.rectangle(
                viz,
                (x1, y1 - label_size[1] - 10),
                (x1 + label_size[0], y1),
                color,
                -1
            )
            
            # Draw label text
            cv2.putText(
                viz,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )
        
        # Add statistics overlay
        stats_text = [
            f"Detections: {len(predictions)}",
            f"Avg Confidence: {np.mean([p.detection.confidence * p.classification.confidence for p in predictions]):.2f}" if predictions else "N/A",
            f"FPS: {1 / self.performance_stats['avg_total_time']:.1f}" if self.performance_stats['avg_total_time'] > 0 else "N/A"
        ]
        
        y_offset = 30
        for text in stats_text:
            cv2.putText(
                viz,
                text,
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )
            y_offset += 25
        
        return viz
    
    def _update_stats(
        self,
        detection_time: float,
        classification_time: float,
        total_time: float,
        num_detections: int
    ):
        """Update performance statistics"""
        n = self.performance_stats['total_images']
        
        # Update running averages
        self.performance_stats['avg_detection_time'] = \
            (self.performance_stats['avg_detection_time'] * n + detection_time) / (n + 1)
        self.performance_stats['avg_classification_time'] = \
            (self.performance_stats['avg_classification_time'] * n + classification_time) / (n + 1)
        self.performance_stats['avg_total_time'] = \
            (self.performance_stats['avg_total_time'] * n + total_time) / (n + 1)
        
        # Update counts
        self.performance_stats['total_images'] += 1
        self.performance_stats['total_detections'] += num_detections
        self.performance_stats['total_classifications'] += num_detections
    
    def get_performance_report(self) -> Dict:
        """Get detailed performance report"""
        if self.performance_stats['total_images'] == 0:
            return {"message": "No images processed yet"}
        
        return {
            "total_images_processed": self.performance_stats['total_images'],
            "total_fish_detected": self.performance_stats['total_detections'],
            "avg_fish_per_image": self.performance_stats['total_detections'] / 
                                  self.performance_stats['total_images'],
            "avg_detection_time_ms": self.performance_stats['avg_detection_time'] * 1000,
            "avg_classification_time_ms": self.performance_stats['avg_classification_time'] * 1000,
            "avg_total_time_ms": self.performance_stats['avg_total_time'] * 1000,
            "avg_fps": 1 / self.performance_stats['avg_total_time'] 
                      if self.performance_stats['avg_total_time'] > 0 else 0,
            "detection_throughput": 1 / self.performance_stats['avg_detection_time']
                                   if self.performance_stats['avg_detection_time'] > 0 else 0,
            "classification_throughput": self.performance_stats['total_detections'] /
                                        (self.performance_stats['avg_classification_time'] * 
                                         self.performance_stats['total_images'])
                                        if self.performance_stats['avg_classification_time'] > 0 else 0
        }
    
    def optimize_for_deployment(self):
        """Optimize pipeline for deployment"""
        logger.info("Optimizing pipeline for deployment...")
        
        # Set models to eval mode
        self.detector.model.eval()
        self.classifier.model.eval()
        
        # Enable cudnn benchmarking if using GPU
        if self.config['use_gpu']:
            torch.backends.cudnn.benchmark = True
        
        # Compile models if PyTorch 2.0+
        if hasattr(torch, 'compile'):
            try:
                self.detector.model = torch.compile(self.detector.model)
                self.classifier.model = torch.compile(self.classifier.model)
                logger.info("Models compiled with torch.compile()")
            except:
                logger.warning("torch.compile() failed, using standard models")
        
        logger.info("Pipeline optimized for deployment")
    
    def save_pipeline(self, save_dir: Union[str, Path]):
        """Save complete pipeline configuration and weights"""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save configuration
        import json
        with open(save_dir / "pipeline_config.json", 'w') as f:
            json.dump(self.config, f, indent=2, default=str)
        
        # Save detector
        self.detector.save_checkpoint(str(save_dir / "detector.pth"))
        
        # Save classifier
        self.classifier.save_checkpoint(str(save_dir / "classifier.pth"))
        
        # Save performance stats
        with open(save_dir / "performance_stats.json", 'w') as f:
            json.dump(self.performance_stats, f, indent=2)
        
        logger.info(f"Pipeline saved to {save_dir}")
    
    def load_pipeline(self, load_dir: Union[str, Path]):
        """Load pipeline configuration and weights"""
        load_dir = Path(load_dir)
        
        # Load configuration
        import json
        with open(load_dir / "pipeline_config.json", 'r') as f:
            self.config = json.load(f)
        
        # Load detector
        self.detector.load_checkpoint(str(load_dir / "detector.pth"))
        
        # Load classifier
        self.classifier.load_checkpoint(str(load_dir / "classifier.pth"))
        
        # Load performance stats
        if (load_dir / "performance_stats.json").exists():
            with open(load_dir / "performance_stats.json", 'r') as f:
                self.performance_stats = json.load(f)
        
        logger.info(f"Pipeline loaded from {load_dir}")


if __name__ == "__main__":
    # Example usage
    logger.info("Testing two-stage pipeline...")
    
    # Import models (assuming they're available)
    from detection_models import create_detector
    from classification_models import create_classifier
    
    # Create mock models for testing
    detector_config = {
        'model_size': 's',
        'num_classes': 10,  # Fish/no-fish + basic categories
        'conf_threshold': 0.25
    }
    
    classifier_config = {
        'num_classes': 100,  # 100 fish species
        'pretrained': True
    }
    
    # Initialize models
    detector = create_detector('yolov8', detector_config)
    classifier = create_classifier('efficientnet_b0', classifier_config)
    
    # Create pipeline
    pipeline_config = {
        'detection_threshold': 0.5,
        'classification_threshold': 0.3,
        'nms_threshold': 0.4,
        'return_crops': True
    }
    
    pipeline = TwoStagePipeline(detector, classifier, pipeline_config)
    
    # Test with dummy image
    dummy_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    
    # Process image
    predictions, visualization = pipeline.process_image(dummy_image, return_visualization=True)
    
    logger.info(f"Found {len(predictions)} fish in image")
    
    # Get performance report
    report = pipeline.get_performance_report()
    logger.info(f"Performance report: {report}")
    
    # Save pipeline
    pipeline.save_pipeline("./pipeline_checkpoint")
    logger.info("Pipeline saved successfully")
