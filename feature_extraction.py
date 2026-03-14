"""
Feature Extraction Module for Face Recognition
Implements LPQ (Local Phase Quantization) and utility functions
"""

import numpy as np
from scipy import ndimage, signal
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from skimage import io
import cv2
from PIL import Image


def lpq_transform(image, window_size=3):
    """
    Extract Local Phase Quantization (LPQ) features from an image.
    
    LPQ is based on the Fourier transform phase information of local patches.
    It's robust to blur and lighting changes.
    
    Parameters:
    -----------
    image : ndarray
        Input grayscale image (2D array)
    window_size : int
        Size of the local neighborhood (default: 3x3)
    
    Returns:
    --------
    lpq_histogram : ndarray
        Histogram of LPQ codes (256-bin histogram)
    """
    if len(image.shape) != 2:
        raise ValueError("Image must be grayscale (2D)")
    
    # Define 2D Fourier transform basis
    # Use 3x3 neighborhood
    u = np.array([[0, 1], [1, 0], [1, 1], [1, -1]], dtype=np.float32)
    
    # Pad image
    image = np.double(image)
    padded = np.pad(image, ((1, 1), (1, 1)), mode='edge')
    
    # Extract phase information using local Fourier transform
    lpq_map = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)
    
    for i in range(1, image.shape[0] + 1):
        for j in range(1, image.shape[1] + 1):
            # Get 3x3 neighborhood
            window = padded[i-1:i+2, j-1:j+2]
            
            # Compute phase information
            phase_bits = 0
            for bit, (ux, uy) in enumerate(u):
                # Simplified LPQ: compute local phase by comparing pixel values
                kernel = np.array([[-ux, -uy], [ux, uy]], dtype=np.float32)
                response = np.sum(window * np.pad(kernel, ((1, 0), (1, 0))))
                if response >= 0:
                    phase_bits |= (1 << bit)
            
            lpq_map[i-1, j-1] = phase_bits
    
    # Create histogram of LPQ codes
    lpq_histogram, _ = np.histogram(lpq_map, bins=256, range=(0, 256))
    lpq_histogram = lpq_histogram.astype(np.float32)
    
    # Normalize histogram
    if np.sum(lpq_histogram) > 0:
        lpq_histogram = lpq_histogram / np.sum(lpq_histogram)
    
    return lpq_histogram


def extract_lpq_features(image_array, window_size=3):
    """
    Extract LPQ features from an image array.
    Handles both grayscale and color images.
    
    Parameters:
    -----------
    image_array : ndarray
        Input image (can be grayscale or color)
    window_size : int
        Window size for LPQ extraction
    
    Returns:
    --------
    features : ndarray
        LPQ feature vector (256-dimensional)
    """
    # Convert to grayscale if color
    if len(image_array.shape) == 3:
        if image_array.shape[2] == 3:
            image_array = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
        elif image_array.shape[2] == 4:
            image_array = cv2.cvtColor(image_array, cv2.COLOR_RGBA2GRAY)
    
    # Ensure image is in proper format
    image_array = np.array(image_array, dtype=np.uint8)
    
    # Extract LPQ features
    features = lpq_transform(image_array, window_size)
    
    return features


class FaceRecognitionModel:
    """
    Face Recognition Model combining PCA and KNN
    """
    
    def __init__(self, n_components=50, k_neighbors=5):
        """
        Initialize the face recognition model.
        
        Parameters:
        -----------
        n_components : int
            Number of principal components for PCA
        k_neighbors : int
            Number of neighbors for KNN classifier
        """
        self.n_components = n_components
        self.k_neighbors = k_neighbors
        self.pca = PCA(n_components=n_components, random_state=42)
        self.knn = KNeighborsClassifier(n_neighbors=k_neighbors, metric='euclidean')
        self.is_trained = False
        self.feature_dim = None
        
    def train(self, X_features, y_labels):
        """
        Train the model on feature vectors and labels.
        
        Parameters:
        -----------
        X_features : ndarray
            Feature matrix (n_samples, n_features)
        y_labels : ndarray
            Target labels
        
        Returns:
        --------
        training_accuracy : float
            Accuracy on training set
        """
        # Apply PCA
        X_pca = self.pca.fit_transform(X_features)
        self.feature_dim = X_features.shape[1]
        
        # Train KNN
        self.knn.fit(X_pca, y_labels)
        self.is_trained = True
        
        # Calculate training accuracy
        y_pred = self.knn.predict(X_pca)
        training_accuracy = accuracy_score(y_labels, y_pred)
        
        return training_accuracy
    
    def predict(self, X_features):
        """
        Predict labels for new samples.
        
        Parameters:
        -----------
        X_features : ndarray
            Feature vectors (n_samples, n_features)
        
        Returns:
        --------
        predictions : ndarray
            Predicted labels
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        X_pca = self.pca.transform(X_features)
        return self.knn.predict(X_pca)
    
    def predict_proba(self, X_features):
        """
        Get prediction probabilities.
        
        Parameters:
        -----------
        X_features : ndarray
            Feature vectors
        
        Returns:
        --------
        distances : ndarray
            Distances to k-nearest neighbors
        indices : ndarray
            Indices of k-nearest neighbors
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        X_pca = self.pca.transform(X_features)
        distances, indices = self.knn.kneighbors(X_pca)
        return distances, indices
    
    def evaluate(self, X_features, y_labels):
        """
        Evaluate model on test set.
        
        Parameters:
        -----------
        X_features : ndarray
            Feature vectors
        y_labels : ndarray
            True labels
        
        Returns:
        --------
        metrics : dict
            Dictionary containing accuracy, confusion matrix, etc.
        """
        y_pred = self.predict(X_features)
        accuracy = accuracy_score(y_labels, y_pred)
        conf_matrix = confusion_matrix(y_labels, y_pred)
        
        return {
            'accuracy': accuracy,
            'confusion_matrix': conf_matrix,
            'predictions': y_pred,
            'classification_report': classification_report(y_labels, y_pred)
        }
    
    def update_k(self, new_k):
        """
        Update k value and retrain KNN.
        
        Parameters:
        -----------
        new_k : int
            New k value
        """
        self.k_neighbors = new_k
        self.knn = KNeighborsClassifier(n_neighbors=new_k, metric='euclidean')
        
        # Retrain with existing PCA transform
        if self.is_trained:
            X_pca = self.pca.transform(np.array([]))  # Will be updated during prediction


def load_and_preprocess_image(image_path_or_array, size=(100, 100)):
    """
    Load and preprocess an image.
    
    Parameters:
    -----------
    image_path_or_array : str or ndarray
        Path to image file or numpy array
    size : tuple
        Target image size
    
    Returns:
    --------
    processed_image : ndarray
        Processed image array
    """
    if isinstance(image_path_or_array, str):
        image = cv2.imread(image_path_or_array, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Could not load image from {image_path_or_array}")
    else:
        image = image_path_or_array
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    
    # Resize to standard size
    image = cv2.resize(image, size)
    
    # Normalize
    image = image / 255.0
    
    return image
