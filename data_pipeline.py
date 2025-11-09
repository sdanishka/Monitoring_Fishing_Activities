"""
FishNet Dataset Pipeline Implementation
MSc Dissertation: Fishing Activity Monitoring
Author: [Your Name]
Date: 2024
"""

import os
import json
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from typing import Dict, List, Tuple, Optional
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FishNetDataset(Dataset):
    """
    Custom Dataset class for FishNet Open Images Database
    Supports both detection and classification tasks
    """
    
    def __init__(
        self,
        data_dir: str,
        annotations_file: str,
        mode: str = 'detection',  # 'detection' or 'classification'
        transform: Optional[A.Compose] = None,
        target_size: Tuple[int, int] = (640, 640),
        min_visibility: float = 0.3,
        species_mapping: Optional[Dict] = None
    ):
        """
        Initialize FishNet Dataset
        
        Args:
            data_dir: Path to images directory
            annotations_file: Path to annotations (COCO format)
            mode: Task mode - 'detection' or 'classification'
            transform: Albumentations transform pipeline
            target_size: Target image size (width, height)
            min_visibility: Minimum visibility threshold for boxes
            species_mapping: Dictionary mapping species IDs to names
        """
        self.data_dir = Path(data_dir)
        self.mode = mode
        self.target_size = target_size
        self.min_visibility = min_visibility
        
        # Load annotations
        with open(annotations_file, 'r') as f:
            self.annotations = json.load(f)
        
        # Process annotations
        self._process_annotations()
        
        # Set up transforms
        self.transform = transform if transform else self._get_default_transforms()
        
        # Species mapping
        self.species_mapping = species_mapping or self._create_species_mapping()
        
        logger.info(f"Loaded {len(self.images)} images with {len(self.species_mapping)} species")
        
    def _process_annotations(self):
        """Process COCO format annotations into usable format"""
        # Create image ID to annotations mapping
        self.image_id_to_annotations = {}
        for ann in self.annotations['annotations']:
            image_id = ann['image_id']
            if image_id not in self.image_id_to_annotations:
                self.image_id_to_annotations[image_id] = []
            self.image_id_to_annotations[image_id].append(ann)
        
        # Create image ID to image info mapping
        self.image_id_to_info = {
            img['id']: img for img in self.annotations['images']
        }
        
        # Filter images with annotations
        self.images = [
            img for img in self.annotations['images']
            if img['id'] in self.image_id_to_annotations
        ]
        
        # Category mapping
        self.category_id_to_name = {
            cat['id']: cat['name'] for cat in self.annotations['categories']
        }
        
    def _create_species_mapping(self) -> Dict:
        """Create species ID to name mapping"""
        return {
            idx: name for idx, name in enumerate(
                sorted(set(self.category_id_to_name.values()))
            )
        }
        
    def _get_default_transforms(self) -> A.Compose:
        """Get default augmentation pipeline"""
        if self.mode == 'detection':
            return A.Compose([
                A.Resize(self.target_size[0], self.target_size[1]),
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(
                    brightness_limit=0.2,
                    contrast_limit=0.2,
                    p=0.5
                ),
                A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
                A.RandomRotate90(p=0.2),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2()
            ], bbox_params=A.BboxParams(
                format='coco',
                label_fields=['labels'],
                min_visibility=self.min_visibility
            ))
        else:  # classification
            return A.Compose([
                A.Resize(224, 224),  # Standard size for classification
                A.HorizontalFlip(p=0.5),
                A.ShiftScaleRotate(
                    shift_limit=0.1,
                    scale_limit=0.1,
                    rotate_limit=15,
                    p=0.5
                ),
                A.RandomBrightnessContrast(p=0.5),
                A.CoarseDropout(
                    max_holes=8,
                    max_height=32,
                    max_width=32,
                    p=0.3
                ),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2()
            ])
    
    def __len__(self) -> int:
        """Return dataset size"""
        return len(self.images)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict]:
        """
        Get item from dataset
        
        Returns:
            image: Transformed image tensor
            target: Dictionary containing boxes, labels, and other info
        """
        # Get image info
        img_info = self.images[idx]
        img_path = self.data_dir / img_info['file_name']
        
        # Load image
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Get annotations
        annotations = self.image_id_to_annotations[img_info['id']]
        
        if self.mode == 'detection':
            return self._get_detection_item(image, annotations, img_info)
        else:
            return self._get_classification_item(image, annotations)
    
    def _get_detection_item(
        self, 
        image: np.ndarray, 
        annotations: List[Dict],
        img_info: Dict
    ) -> Tuple[torch.Tensor, Dict]:
        """Process item for detection task"""
        # Extract bounding boxes and labels
        boxes = []
        labels = []
        
        for ann in annotations:
            # COCO format: [x, y, width, height]
            bbox = ann['bbox']
            boxes.append(bbox)
            labels.append(ann['category_id'])
        
        # Apply transforms
        transformed = self.transform(
            image=image,
            bboxes=boxes,
            labels=labels
        )
        
        # Convert to format expected by models
        target = {
            'boxes': torch.tensor(transformed['bboxes'], dtype=torch.float32),
            'labels': torch.tensor(transformed['labels'], dtype=torch.int64),
            'image_id': torch.tensor([img_info['id']]),
            'area': torch.tensor([ann['area'] for ann in annotations], dtype=torch.float32),
            'iscrowd': torch.zeros(len(annotations), dtype=torch.int64)
        }
        
        # Convert boxes from COCO to [x1, y1, x2, y2] format
        if len(target['boxes']) > 0:
            target['boxes'][:, 2] += target['boxes'][:, 0]  # x2 = x + width
            target['boxes'][:, 3] += target['boxes'][:, 1]  # y2 = y + height
        
        return transformed['image'], target
    
    def _get_classification_item(
        self,
        image: np.ndarray,
        annotations: List[Dict]
    ) -> Tuple[torch.Tensor, int]:
        """Process item for classification task"""
        # For classification, use the first annotation's category
        # In practice, you might want to crop individual fish
        if annotations:
            label = annotations[0]['category_id']
            
            # Optionally crop to bounding box
            if 'bbox' in annotations[0]:
                x, y, w, h = annotations[0]['bbox']
                image = image[int(y):int(y+h), int(x):int(x+w)]
        else:
            label = -1  # No annotation
        
        # Apply transforms
        transformed = self.transform(image=image)
        
        return transformed['image'], label


class FishNetDataModule:
    """
    Data module for managing train/val/test splits and dataloaders
    """
    
    def __init__(
        self,
        data_dir: str,
        annotations_dir: str,
        batch_size: int = 32,
        num_workers: int = 4,
        train_split: float = 0.7,
        val_split: float = 0.15,
        test_split: float = 0.15,
        mode: str = 'detection',
        seed: int = 42
    ):
        """
        Initialize data module
        
        Args:
            data_dir: Path to images
            annotations_dir: Path to annotation files
            batch_size: Batch size for dataloaders
            num_workers: Number of workers for data loading
            train_split: Training data fraction
            val_split: Validation data fraction
            test_split: Test data fraction
            mode: 'detection' or 'classification'
            seed: Random seed for reproducibility
        """
        self.data_dir = data_dir
        self.annotations_dir = annotations_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.mode = mode
        
        # Set random seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        # Split ratios
        assert train_split + val_split + test_split == 1.0
        self.train_split = train_split
        self.val_split = val_split
        self.test_split = test_split
        
        # Initialize datasets
        self._setup_datasets()
        
    def _setup_datasets(self):
        """Setup train/val/test datasets"""
        # Load full dataset to get indices
        full_dataset = FishNetDataset(
            self.data_dir,
            f"{self.annotations_dir}/annotations.json",
            mode=self.mode
        )
        
        # Calculate split sizes
        n_total = len(full_dataset)
        n_train = int(n_total * self.train_split)
        n_val = int(n_total * self.val_split)
        n_test = n_total - n_train - n_val
        
        # Random split
        indices = np.random.permutation(n_total)
        train_indices = indices[:n_train]
        val_indices = indices[n_train:n_train + n_val]
        test_indices = indices[n_train + n_val:]
        
        # Create subset datasets
        self.train_dataset = torch.utils.data.Subset(full_dataset, train_indices)
        self.val_dataset = torch.utils.data.Subset(full_dataset, val_indices)
        self.test_dataset = torch.utils.data.Subset(full_dataset, test_indices)
        
        logger.info(f"Dataset splits - Train: {n_train}, Val: {n_val}, Test: {n_test}")
        
    def train_dataloader(self) -> DataLoader:
        """Get training dataloader"""
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=self._collate_fn if self.mode == 'detection' else None,
            pin_memory=torch.cuda.is_available()
        )
    
    def val_dataloader(self) -> DataLoader:
        """Get validation dataloader"""
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=self._collate_fn if self.mode == 'detection' else None,
            pin_memory=torch.cuda.is_available()
        )
    
    def test_dataloader(self) -> DataLoader:
        """Get test dataloader"""
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=self._collate_fn if self.mode == 'detection' else None,
            pin_memory=torch.cuda.is_available()
        )
    
    @staticmethod
    def _collate_fn(batch):
        """Custom collate function for detection"""
        return tuple(zip(*batch))


class DataAugmentation:
    """
    Advanced data augmentation strategies for underwater imagery
    """
    
    @staticmethod
    def get_heavy_augmentation() -> A.Compose:
        """Heavy augmentation for training robust models"""
        return A.Compose([
            A.Resize(640, 640),
            A.OneOf([
                A.HorizontalFlip(p=1),
                A.VerticalFlip(p=1),
                A.RandomRotate90(p=1),
            ], p=0.5),
            A.OneOf([
                A.MotionBlur(p=1),
                A.MedianBlur(blur_limit=3, p=1),
                A.GaussianBlur(p=1),
            ], p=0.3),
            A.OneOf([
                A.OpticalDistortion(p=1),
                A.GridDistortion(p=1),
                A.ElasticTransform(p=1),
            ], p=0.3),
            A.OneOf([
                A.CLAHE(clip_limit=4.0, p=1),
                A.Sharpen(p=1),
                A.Emboss(p=1),
            ], p=0.3),
            A.RandomBrightnessContrast(
                brightness_limit=0.3,
                contrast_limit=0.3,
                p=0.5
            ),
            A.HueSaturationValue(
                hue_shift_limit=20,
                sat_shift_limit=30,
                val_shift_limit=20,
                p=0.5
            ),
            # Simulate underwater conditions
            A.RGBShift(
                r_shift_limit=20,
                g_shift_limit=20,
                b_shift_limit=30,  # Blue shift for water
                p=0.5
            ),
            A.RandomFog(
                fog_coef_lower=0.1,
                fog_coef_upper=0.3,
                alpha_coef=0.3,
                p=0.3
            ),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ], bbox_params=A.BboxParams(
            format='coco',
            label_fields=['labels'],
            min_visibility=0.3
        ))
    
    @staticmethod
    def get_rag_augmentation() -> A.Compose:
        """
        Retrieval-Augmented Generation inspired augmentation
        Simulates various underwater conditions
        """
        return A.Compose([
            A.Resize(640, 640),
            # Simulate different water conditions
            A.OneOf([
                # Clear water
                A.Compose([
                    A.RandomBrightnessContrast(
                        brightness_limit=0.1,
                        contrast_limit=0.1,
                        p=1
                    ),
                ]),
                # Murky water
                A.Compose([
                    A.RandomFog(
                        fog_coef_lower=0.3,
                        fog_coef_upper=0.5,
                        p=1
                    ),
                    A.GaussianBlur(blur_limit=(3, 7), p=1),
                ]),
                # Deep water (low light)
                A.Compose([
                    A.RandomBrightnessContrast(
                        brightness_limit=(-0.3, -0.1),
                        contrast_limit=(-0.2, 0),
                        p=1
                    ),
                    A.RGBShift(
                        r_shift_limit=(-20, 0),
                        g_shift_limit=(-15, 0),
                        b_shift_limit=(0, 30),
                        p=1
                    ),
                ]),
            ], p=1.0),
            # Add noise and artifacts
            A.OneOf([
                A.GaussNoise(var_limit=(10, 50), p=1),
                A.ISONoise(
                    color_shift=(0.01, 0.05),
                    intensity=(0.1, 0.5),
                    p=1
                ),
                A.MultiplicativeNoise(
                    multiplier=(0.9, 1.1),
                    p=1
                ),
            ], p=0.5),
            # Geometric transforms
            A.ShiftScaleRotate(
                shift_limit=0.1,
                scale_limit=0.1,
                rotate_limit=15,
                border_mode=cv2.BORDER_CONSTANT,
                p=0.5
            ),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ], bbox_params=A.BboxParams(
            format='coco',
            label_fields=['labels'],
            min_visibility=0.2
        ))


def visualize_augmentations(
    dataset: FishNetDataset,
    augmentation: A.Compose,
    n_samples: int = 5
):
    """
    Visualize augmentation effects on sample images
    
    Args:
        dataset: FishNet dataset instance
        augmentation: Augmentation pipeline
        n_samples: Number of samples to visualize
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    
    fig, axes = plt.subplots(n_samples, 2, figsize=(12, 3*n_samples))
    
    for i in range(n_samples):
        # Get original image
        img_info = dataset.images[i]
        img_path = dataset.data_dir / img_info['file_name']
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Get annotations
        annotations = dataset.image_id_to_annotations[img_info['id']]
        boxes = [ann['bbox'] for ann in annotations]
        labels = [ann['category_id'] for ann in annotations]
        
        # Apply augmentation
        augmented = augmentation(image=image, bboxes=boxes, labels=labels)
        
        # Plot original
        axes[i, 0].imshow(image)
        axes[i, 0].set_title('Original')
        axes[i, 0].axis('off')
        
        # Add boxes to original
        for bbox in boxes:
            rect = patches.Rectangle(
                (bbox[0], bbox[1]), bbox[2], bbox[3],
                linewidth=2, edgecolor='r', facecolor='none'
            )
            axes[i, 0].add_patch(rect)
        
        # Plot augmented
        # Convert tensor back to numpy
        aug_img = augmented['image'].permute(1, 2, 0).numpy()
        # Denormalize
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        aug_img = aug_img * std + mean
        aug_img = np.clip(aug_img, 0, 1)
        
        axes[i, 1].imshow(aug_img)
        axes[i, 1].set_title('Augmented')
        axes[i, 1].axis('off')
        
        # Add boxes to augmented
        for bbox in augmented['bboxes']:
            rect = patches.Rectangle(
                (bbox[0], bbox[1]), bbox[2]-bbox[0], bbox[3]-bbox[1],
                linewidth=2, edgecolor='g', facecolor='none'
            )
            axes[i, 1].add_patch(rect)
    
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/augmentation_examples.png', dpi=150, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    # Example usage
    logger.info("Initializing FishNet data pipeline...")
    
    # Create data module
    data_module = FishNetDataModule(
        data_dir="/path/to/fishnet/images",
        annotations_dir="/path/to/fishnet/annotations",
        batch_size=16,
        num_workers=4,
        mode='detection'
    )
    
    # Get dataloaders
    train_loader = data_module.train_dataloader()
    val_loader = data_module.val_dataloader()
    test_loader = data_module.test_dataloader()
    
    logger.info(f"Train batches: {len(train_loader)}")
    logger.info(f"Val batches: {len(val_loader)}")
    logger.info(f"Test batches: {len(test_loader)}")
    
    # Test iteration
    for batch_idx, (images, targets) in enumerate(train_loader):
        logger.info(f"Batch {batch_idx}: {images[0].shape}, {len(targets)} targets")
        if batch_idx >= 2:
            break
