"""
Streamlit Deployment Application
MSc Dissertation: Fishing Activity Monitoring
Interactive web application for fish detection and classification
Author: [Your Name]
Date: 2024
"""

import streamlit as st
import torch
import cv2
import numpy as np
from PIL import Image
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import time
import json
from typing import Dict, List, Optional, Tuple
import base64
from io import BytesIO
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Fish Species Detection & Classification",
    page_icon="🐟",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main {
        padding-top: 2rem;
    }
    .stButton > button {
        width: 100%;
        background-color: #0066cc;
        color: white;
    }
    .stButton > button:hover {
        background-color: #0052a3;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .species-card {
        border: 2px solid #0066cc;
        border-radius: 10px;
        padding: 10px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)


class FishDetectionApp:
    """
    Main Streamlit application for fish detection and classification
    """
    
    def __init__(self):
        """Initialize the application"""
        self.initialize_session_state()
        self.load_models()

    def initialize_session_state(self):
        """Initialize session state variables"""
        if 'processed_images' not in st.session_state:
            st.session_state.processed_images = []
        if 'detection_history' not in st.session_state:
            st.session_state.detection_history = []
        if 'model_loaded' not in st.session_state:
            st.session_state.model_loaded = False
        if 'pipeline' not in st.session_state:
            st.session_state.pipeline = None
        if 'species_database' not in st.session_state:
            st.session_state.species_database = self.load_species_database()

    @staticmethod
    @st.cache_resource
    def load_models():
        """Load detection and classification models"""
        # Import required modules
        try:
            from two_stage_pipeline import TwoStagePipeline
            from detection_models import create_detector
            from classification_models import create_classifier

            # Load configurations
            detector_config = {
                'model_size': 's',
                'num_classes': 10,
                'conf_threshold': 0.25,
                'iou_threshold': 0.45
            }

            classifier_config = {
                'num_classes': 100,
                'pretrained': True,
                'use_mixed_precision': True
            }


            # Create models
            with st.spinner("Loading detection model..."):
                detector = create_detector('yolov8', detector_config)
                # Load pretrained weights if available
                detector_path = Path('./models/detector_best.pth')
                if detector_path.exists():
                    detector.load_checkpoint(str(detector_path))
            
            with st.spinner("Loading classification model..."):
                classifier = create_classifier('efficientnet_b0', classifier_config)
                # Load pretrained weights if available
                classifier_path = Path('./models/classifier_best.pth')
                if classifier_path.exists():
                    classifier.load_checkpoint(str(classifier_path))
            
            # Create pipeline
            pipeline_config = {
                'detection_threshold': 0.5,
                'classification_threshold': 0.3,
                'nms_threshold': 0.4,
                'return_crops': True
            }
            
            pipeline = TwoStagePipeline(detector, classifier, pipeline_config)
            pipeline.optimize_for_deployment()
            
            return pipeline, True
            
        except Exception as e:
            st.error(f"Error loading models: {str(e)}")
            return None, False
    
    def load_species_database(self) -> Dict:
        """Load species information database"""
        # This would be loaded from a JSON file in practice
        species_db = {
            "Tuna": {
                "scientific_name": "Thunnus",
                "conservation_status": "Vulnerable",
                "habitat": "Open ocean",
                "commercial_value": "High",
                "description": "Large, fast-swimming fish found in warm seas",
                "min_size_cm": 50,
                "max_size_cm": 250
            },
            "Salmon": {
                "scientific_name": "Salmo salar",
                "conservation_status": "Least Concern",
                "habitat": "North Atlantic and Pacific",
                "commercial_value": "High",
                "description": "Anadromous fish that migrate between fresh and salt water",
                "min_size_cm": 30,
                "max_size_cm": 150
            },
            "Cod": {
                "scientific_name": "Gadus morhua",
                "conservation_status": "Vulnerable",
                "habitat": "Cold waters of North Atlantic",
                "commercial_value": "High",
                "description": "Important commercial fish with mild flavor",
                "min_size_cm": 20,
                "max_size_cm": 200
            },
            # Add more species...
        }
        return species_db
    
    def run(self):
        """Main application loop"""
        # Header
        self.render_header()
        
        # Sidebar
        self.render_sidebar()
        
        # Main content
        tab1, tab2, tab3, tab4 = st.tabs([
            "🎯 Detection", 
            "📊 Analytics", 
            "📚 Species Database",
            "⚙️ Settings"
        ])
        
        with tab1:
            self.render_detection_tab()
        
        with tab2:
            self.render_analytics_tab()
        
        with tab3:
            self.render_database_tab()
        
        with tab4:
            self.render_settings_tab()
    
    def render_header(self):
        """Render application header"""
        col1, col2, col3 = st.columns([1, 3, 1])
        
        with col2:
            st.title("🐟 Fish Species Detection & Classification System")
            st.markdown("""
            <p style='text-align: center; color: gray;'>
            Advanced Deep Learning Pipeline for Sustainable Fisheries Management
            </p>
            """, unsafe_allow_html=True)
        
        # Display model status
        if st.session_state.model_loaded:
            st.success("✅ Models loaded and ready")
        else:
            st.warning("⏳ Loading models...")
            if st.button("Reload Models"):
                self.load_models()
    
    def render_sidebar(self):
        """Render sidebar with controls"""
        st.sidebar.title("🎛️ Control Panel")
        
        # Model selection
        st.sidebar.subheader("Model Configuration")
        
        detection_model = st.sidebar.selectbox(
            "Detection Model",
            ["YOLOv8", "Faster R-CNN", "DETR"],
            index=0
        )
        
        classification_model = st.sidebar.selectbox(
            "Classification Model",
            ["EfficientNet-B0", "ResNet50"],
            index=0
        )
        
        # Threshold controls
        st.sidebar.subheader("Detection Parameters")
        
        detection_threshold = st.sidebar.slider(
            "Detection Confidence",
            min_value=0.1,
            max_value=1.0,
            value=0.5,
            step=0.05
        )
        
        classification_threshold = st.sidebar.slider(
            "Classification Confidence",
            min_value=0.1,
            max_value=1.0,
            value=0.3,
            step=0.05
        )
        
        nms_threshold = st.sidebar.slider(
            "NMS Threshold",
            min_value=0.1,
            max_value=1.0,
            value=0.4,
            step=0.05
        )
        
        # Update pipeline configuration
        if st.session_state.pipeline:
            st.session_state.pipeline.config['detection_threshold'] = detection_threshold
            st.session_state.pipeline.config['classification_threshold'] = classification_threshold
            st.session_state.pipeline.config['nms_threshold'] = nms_threshold
        
        # Performance metrics
        st.sidebar.subheader("📈 Performance Metrics")
        
        if st.session_state.pipeline:
            perf = st.session_state.pipeline.get_performance_report()
            
            if perf.get('total_images_processed', 0) > 0:
                st.sidebar.metric("Images Processed", perf['total_images_processed'])
                st.sidebar.metric("Avg FPS", f"{perf['avg_fps']:.1f}")
                st.sidebar.metric("Avg Latency", f"{perf['avg_total_time_ms']:.1f} ms")
                st.sidebar.metric("Fish Detected", perf['total_fish_detected'])
    
    def render_detection_tab(self):
        """Render detection interface"""
        st.header("🎯 Fish Detection & Classification")
        
        # File upload
        col1, col2 = st.columns([2, 1])
        
        with col1:
            uploaded_file = st.file_uploader(
                "Choose an image or video",
                type=['jpg', 'jpeg', 'png', 'mp4', 'avi'],
                help="Upload an image or video for fish detection"
            )
            
            # Camera input
            use_camera = st.checkbox("Use camera input")
            if use_camera:
                camera_image = st.camera_input("Take a picture")
                if camera_image:
                    uploaded_file = camera_image
        
        with col2:
            st.markdown("### Quick Actions")
            
            if st.button("🔍 Process Image", type="primary"):
                if uploaded_file and st.session_state.pipeline:
                    self.process_image(uploaded_file)
                else:
                    st.error("Please upload an image and ensure models are loaded")
            
            if st.button("📥 Download Results"):
                self.download_results()
            
            if st.button("🗑️ Clear History"):
                st.session_state.processed_images = []
                st.session_state.detection_history = []
                st.success("History cleared")
        
        # Display results
        if st.session_state.processed_images:
            self.display_results()
    
    def process_image(self, uploaded_file):
        """Process uploaded image through pipeline"""
        # Load image
        image = Image.open(uploaded_file)
        image_np = np.array(image)
        
        # Process through pipeline
        with st.spinner("Processing image..."):
            start_time = time.time()
            
            predictions, visualization = st.session_state.pipeline.process_image(
                image_np,
                return_visualization=True
            )
            
            processing_time = time.time() - start_time
        
        # Store results
        result = {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'filename': uploaded_file.name if hasattr(uploaded_file, 'name') else 'camera_image',
            'predictions': predictions,
            'visualization': visualization,
            'processing_time': processing_time,
            'num_detections': len(predictions)
        }
        
        st.session_state.processed_images.append(result)
        st.session_state.detection_history.append({
            'timestamp': result['timestamp'],
            'filename': result['filename'],
            'num_detections': result['num_detections'],
            'processing_time': result['processing_time']
        })
        
        st.success(f"✅ Detected {len(predictions)} fish in {processing_time:.2f} seconds")
    
    def display_results(self):
        """Display detection results"""
        st.subheader("📊 Detection Results")
        
        # Get latest result
        latest_result = st.session_state.processed_images[-1]
        
        # Display visualization
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.image(
                latest_result['visualization'],
                caption=f"Processed: {latest_result['filename']}",
                use_column_width=True
            )
        
        with col2:
            # Summary statistics
            st.markdown("### Summary")
            st.metric("Fish Detected", latest_result['num_detections'])
            st.metric("Processing Time", f"{latest_result['processing_time']:.2f}s")
            
            # Species breakdown
            if latest_result['predictions']:
                species_counts = {}
                for pred in latest_result['predictions']:
                    species = pred.classification.species_name
                    species_counts[species] = species_counts.get(species, 0) + 1
                
                st.markdown("### Species Detected")
                for species, count in species_counts.items():
                    st.write(f"• {species}: {count}")
        
        # Detailed predictions
        if latest_result['predictions']:
            st.subheader("🔍 Detailed Predictions")
            
            for i, pred in enumerate(latest_result['predictions'], 1):
                with st.expander(f"Fish #{i}: {pred.classification.species_name}"):
                    col1, col2, col3 = st.columns([1, 2, 2])
                    
                    with col1:
                        if pred.crop_image is not None:
                            # Convert crop to displayable format
                            crop_display = (pred.crop_image.transpose(1, 2, 0) * 255).astype(np.uint8)
                            st.image(crop_display, caption="Detected Fish")
                    
                    with col2:
                        st.markdown("**Detection Info:**")
                        st.write(f"• Confidence: {pred.detection.confidence:.2%}")
                        st.write(f"• Bounding Box: {[int(x) for x in pred.detection.bbox]}")
                    
                    with col3:
                        st.markdown("**Classification Info:**")
                        st.write(f"• Species: {pred.classification.species_name}")
                        st.write(f"• Confidence: {pred.classification.confidence:.2%}")
                        
                        if pred.classification.top5_predictions:
                            st.markdown("**Top 5 Predictions:**")
                            for species, conf in list(pred.classification.top5_predictions.items())[:5]:
                                st.write(f"• {species}: {conf:.2%}")
    
    def render_analytics_tab(self):
        """Render analytics dashboard"""
        st.header("📊 Analytics Dashboard")
        
        if not st.session_state.detection_history:
            st.info("No detection history available. Process some images first.")
            return
        
        # Convert history to DataFrame
        df = pd.DataFrame(st.session_state.detection_history)
        
        # Summary metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Images", len(df))
        
        with col2:
            st.metric("Total Fish Detected", df['num_detections'].sum())
        
        with col3:
            st.metric("Avg Fish per Image", f"{df['num_detections'].mean():.1f}")
        
        with col4:
            st.metric("Avg Processing Time", f"{df['processing_time'].mean():.2f}s")
        
        # Time series plot
        st.subheader("Detection Timeline")
        
        fig = px.line(
            df,
            x='timestamp',
            y='num_detections',
            title='Fish Detections Over Time',
            markers=True
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Processing time distribution
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.histogram(
                df,
                x='processing_time',
                title='Processing Time Distribution',
                nbins=20
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.box(
                df,
                y='num_detections',
                title='Detection Count Distribution'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Detection history table
        st.subheader("Detection History")
        st.dataframe(
            df.sort_values('timestamp', ascending=False),
            use_container_width=True
        )
    
    def render_database_tab(self):
        """Render species database"""
        st.header("📚 Fish Species Database")
        
        # Search functionality
        search_term = st.text_input("🔍 Search species", placeholder="Enter species name...")
        
        # Filter species
        filtered_species = {
            name: info for name, info in st.session_state.species_database.items()
            if search_term.lower() in name.lower()
        } if search_term else st.session_state.species_database
        
        # Display species cards
        for species_name, species_info in filtered_species.items():
            with st.expander(f"🐟 {species_name} ({species_info['scientific_name']})"):
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.markdown(f"**Description:** {species_info['description']}")
                    st.markdown(f"**Habitat:** {species_info['habitat']}")
                    st.markdown(f"**Size Range:** {species_info['min_size_cm']}-{species_info['max_size_cm']} cm")
                
                with col2:
                    # Conservation status with color coding
                    status = species_info['conservation_status']
                    status_colors = {
                        'Least Concern': 'green',
                        'Vulnerable': 'orange',
                        'Endangered': 'red',
                        'Critically Endangered': 'darkred'
                    }
                    color = status_colors.get(status, 'gray')
                    
                    st.markdown(f"**Conservation Status:**")
                    st.markdown(f"<span style='color: {color}; font-weight: bold;'>{status}</span>", 
                              unsafe_allow_html=True)
                    
                    st.markdown(f"**Commercial Value:** {species_info['commercial_value']}")
    
    def render_settings_tab(self):
        """Render settings interface"""
        st.header("⚙️ Settings")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Model Settings")
            
            # Model checkpoint paths
            detector_path = st.text_input(
                "Detector Model Path",
                value="./models/detector_best.pth"
            )
            
            classifier_path = st.text_input(
                "Classifier Model Path",
                value="./models/classifier_best.pth"
            )
            
            if st.button("Load Custom Models"):
                # Load custom model paths
                st.info("Loading custom models...")
                # Implementation would go here
        
        with col2:
            st.subheader("Export Settings")
            
            export_format = st.selectbox(
                "Export Format",
                ["JSON", "CSV", "Excel"]
            )
            
            include_images = st.checkbox("Include processed images", value=True)
            include_crops = st.checkbox("Include fish crops", value=False)
            
            if st.button("Export All Results"):
                self.export_results(export_format, include_images, include_crops)
        
        # Advanced settings
        with st.expander("Advanced Settings"):
            st.subheader("Performance Optimization")
            
            use_gpu = st.checkbox("Use GPU acceleration", value=torch.cuda.is_available())
            batch_size = st.slider("Batch Size", 1, 32, 8)
            num_workers = st.slider("Number of Workers", 0, 8, 4)
            
            st.subheader("Visualization Settings")
            
            show_confidence = st.checkbox("Show confidence scores", value=True)
            show_labels = st.checkbox("Show species labels", value=True)
            bbox_thickness = st.slider("Bounding box thickness", 1, 5, 2)
    
    def download_results(self):
        """Prepare results for download"""
        if not st.session_state.detection_history:
            st.warning("No results to download")
            return
        
        # Create download data
        download_data = {
            'detection_history': st.session_state.detection_history,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'total_images': len(st.session_state.detection_history),
            'total_detections': sum(h['num_detections'] for h in st.session_state.detection_history)
        }
        
        # Convert to JSON
        json_str = json.dumps(download_data, indent=2, default=str)
        
        # Create download link
        b64 = base64.b64encode(json_str.encode()).decode()
        href = f'<a href="data:application/json;base64,{b64}" download="detection_results.json">📥 Download Results (JSON)</a>'
        st.markdown(href, unsafe_allow_html=True)
    
    def export_results(self, format: str, include_images: bool, include_crops: bool):
        """Export results in specified format"""
        if not st.session_state.detection_history:
            st.warning("No results to export")
            return
        
        if format == "CSV":
            df = pd.DataFrame(st.session_state.detection_history)
            csv = df.to_csv(index=False)
            b64 = base64.b64encode(csv.encode()).decode()
            href = f'<a href="data:text/csv;base64,{b64}" download="detection_results.csv">📥 Download CSV</a>'
            st.markdown(href, unsafe_allow_html=True)
        
        elif format == "Excel":
            # Would need to implement Excel export
            st.info("Excel export not yet implemented")
        
        else:  # JSON
            self.download_results()


def main():
    """Main entry point"""
    app = FishDetectionApp()
    
    # Load models if not already loaded
    if not st.session_state.model_loaded:
        pipeline, loaded = app.load_models()
        if loaded:
            st.session_state.pipeline = pipeline
            st.session_state.model_loaded = True
    
    # Run application
    app.run()


if __name__ == "__main__":
    main()
