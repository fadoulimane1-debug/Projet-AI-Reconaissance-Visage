"""
Utility Functions for Face Recognition System
Helper functions for common operations
"""

import numpy as np
import streamlit as st
from PIL import Image
import cv2
import os
import json
from datetime import datetime
from pathlib import Path


# ============================================================================
# IMAGE UTILITIES
# ============================================================================

def save_uploaded_file(uploaded_file, directory="./uploads"):
    """Save uploaded file and return its path"""
    os.makedirs(directory, exist_ok=True)
    
    file_path = os.path.join(
        directory,
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uploaded_file.name}"
    )
    
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    return file_path


def load_image_as_array(file_path_or_upload):
    """Load image as numpy array from file path or uploaded file"""
    if hasattr(file_path_or_upload, 'read'):  # UploadedFile object
        image = Image.open(file_path_or_upload)
    else:  # File path
        image = Image.open(file_path_or_upload)
    
    return np.array(image)


def resize_image(image_array, size):
    """Resize image to specified size"""
    if len(image_array.shape) == 3:
        image = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
    else:
        image = image_array
    
    return cv2.resize(image, size)


def normalize_image(image_array):
    """Normalize image to [0, 1] range"""
    return image_array.astype(np.float32) / 255.0


# ============================================================================
# MODEL UTILITIES
# ============================================================================

def save_model(model, filepath):
    """Save model to file using pickle"""
    import pickle
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    return filepath


def load_model(filepath):
    """Load model from file"""
    import pickle
    with open(filepath, 'rb') as f:
        model = pickle.load(f)
    return model


def get_model_info(model):
    """Get detailed model information"""
    info = {
        'model_type': type(model).__name__,
        'is_trained': model.is_trained,
        'n_components': model.n_components,
        'k_neighbors': model.k_neighbors,
        'feature_dim': model.feature_dim,
        'pca_explained_variance_ratio': float(
            np.sum(model.pca.explained_variance_ratio_)
        ) if model.is_trained else None
    }
    return info


# ============================================================================
# PLOTTING UTILITIES
# ============================================================================

def plot_sample_images(images, labels, target_names, n_samples=12):
    """Plot sample images with labels"""
    import matplotlib.pyplot as plt
    
    n_cols = 4
    n_rows = (n_samples + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 9))
    axes = axes.ravel()
    
    for idx in range(n_samples):
        if idx < len(images):
            ax = axes[idx]
            ax.imshow(images[idx], cmap='gray')
            ax.set_title(target_names[labels[idx]])
            ax.axis('off')
        else:
            axes[idx].axis('off')
    
    plt.tight_layout()
    return fig


def plot_accuracy_comparison(k_values, accuracies):
    """Plot accuracy vs k values"""
    import matplotlib.pyplot as plt
    
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(k_values, accuracies, marker='o', linewidth=2, markersize=8, color='steelblue')
    ax.set_xlabel('K Value', fontsize=12)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title('KNN Classifier: Accuracy vs K Value', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(k_values)
    
    # Add value labels on points
    for x, y in zip(k_values, accuracies):
        ax.text(x, y + 0.01, f'{y:.2%}', ha='center', fontsize=9)
    
    plt.tight_layout()
    return fig


def plot_feature_importance(pca_model, n_features=10):
    """Plot PCA explained variance ratio"""
    import matplotlib.pyplot as plt
    
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    
    # Explained variance ratio
    ax[0].bar(range(n_features), pca_model.explained_variance_ratio_[:n_features])
    ax[0].set_xlabel('Principal Component')
    ax[0].set_ylabel('Explained Variance Ratio')
    ax[0].set_title('PCA: Explained Variance by Component')
    
    # Cumulative explained variance
    cumsum = np.cumsum(pca_model.explained_variance_ratio_)
    ax[1].plot(range(len(cumsum)), cumsum, marker='o')
    ax[1].axhline(y=0.95, color='r', linestyle='--', label='95% Threshold')
    ax[1].set_xlabel('Number of Components')
    ax[1].set_ylabel('Cumulative Explained Variance')
    ax[1].set_title('PCA: Cumulative Explained Variance')
    ax[1].legend()
    ax[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


# ============================================================================
# DATA UTILITIES
# ============================================================================

def get_class_distribution(labels, target_names):
    """Get distribution of classes"""
    unique, counts = np.unique(labels, return_counts=True)
    distribution = {}
    for u, c in zip(unique, counts):
        distribution[target_names[u]] = int(c)
    return distribution


def get_dataset_statistics(X, y, target_names):
    """Get comprehensive dataset statistics"""
    stats = {
        'total_samples': len(X),
        'feature_dimension': X.shape[1],
        'num_classes': len(np.unique(y)),
        'class_names': list(target_names),
        'class_distribution': get_class_distribution(y, target_names),
        'feature_mean': float(np.mean(X)),
        'feature_std': float(np.std(X)),
        'feature_min': float(np.min(X)),
        'feature_max': float(np.max(X))
    }
    return stats


# ============================================================================
# VALIDATION UTILITIES
# ============================================================================

def validate_image_file(uploaded_file):
    """Validate uploaded image file"""
    allowed_extensions = {'jpg', 'jpeg', 'png', 'gif', 'bmp'}
    max_size_mb = 10
    
    # Check extension
    if not any(uploaded_file.name.lower().endswith('.' + ext) for ext in allowed_extensions):
        return False, "Invalid file type. Allowed: JPG, PNG, GIF, BMP"
    
    # Check size
    file_size_mb = len(uploaded_file.getvalue()) / (1024 * 1024)
    if file_size_mb > max_size_mb:
        return False, f"File too large. Max size: {max_size_mb}MB"
    
    return True, "File is valid"


def validate_image_array(image_array, min_width=50, min_height=50):
    """Validate image array dimensions"""
    if len(image_array.shape) < 2:
        return False, "Image must be at least 2D"
    
    h, w = image_array.shape[:2]
    
    if h < min_height or w < min_width:
        return False, f"Image too small. Minimum: {min_width}×{min_height}"
    
    return True, "Image is valid"


# ============================================================================
# LOGGING AND REPORTING
# ============================================================================

def log_prediction(image_name, predicted_person, confidence, k_value):
    """Log prediction result"""
    log_entry = {
        'timestamp': datetime.now().isoformat(),
        'image': image_name,
        'predicted_person': predicted_person,
        'confidence': confidence,
        'k_value': k_value
    }
    
    log_file = './prediction_log.json'
    logs = []
    
    if os.path.exists(log_file):
        with open(log_file, 'r') as f:
            logs = json.load(f)
    
    logs.append(log_entry)
    
    with open(log_file, 'w') as f:
        json.dump(logs, f, indent=2)
    
    return log_entry


def get_prediction_history(limit=10):
    """Get recent predictions"""
    log_file = './prediction_log.json'
    
    if not os.path.exists(log_file):
        return []
    
    with open(log_file, 'r') as f:
        logs = json.load(f)
    
    return logs[-limit:]


# ============================================================================
# PERFORMANCE PROFILING
# ============================================================================

import time

class Timer:
    """Context manager for timing operations"""
    
    def __init__(self, name="Operation"):
        self.name = name
        self.start_time = None
        self.elapsed = None
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, *args):
        self.elapsed = time.time() - self.start_time
        print(f"{self.name} took {self.elapsed:.2f} seconds")


def benchmark_lpq_extraction(images, n_iterations=1):
    """Benchmark LPQ feature extraction"""
    from feature_extraction import extract_lpq_features
    
    total_time = 0
    
    for _ in range(n_iterations):
        start = time.time()
        for image in images:
            extract_lpq_features(image)
        total_time += time.time() - start
    
    avg_time = total_time / (n_iterations * len(images))
    return {
        'total_time': total_time,
        'avg_time_per_image': avg_time,
        'images_per_second': 1 / avg_time
    }


# ============================================================================
# STREAMLIT HELPERS
# ============================================================================

def st_display_metrics(metric_dict):
    """Display multiple metrics in Streamlit"""
    cols = st.columns(len(metric_dict))
    for col, (label, value) in zip(cols, metric_dict.items()):
        with col:
            st.metric(label, value)


def st_display_image_comparison(image1, image2, label1="Before", label2="After"):
    """Display two images side by side in Streamlit"""
    col1, col2 = st.columns(2)
    with col1:
        st.image(image1, caption=label1)
    with col2:
        st.image(image2, caption=label2)


def st_display_dataframe_stats(df):
    """Display dataframe statistics in Streamlit"""
    with st.expander("📊 Dataframe Statistics"):
        st.dataframe({
            'Column': df.columns,
            'Type': df.dtypes,
            'Non-Null': df.notna().sum(),
            'Null': df.isna().sum()
        })
