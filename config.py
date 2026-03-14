"""
Configuration file for Face Recognition System
Adjust these settings to customize application behavior
"""

# ============================================================================
# DATASET CONFIGURATION
# ============================================================================

# Number of people in the dataset
DEFAULT_N_PEOPLE = 20

# Minimum images per person
DEFAULT_MIN_IMAGES_PER_PERSON = 50

# Image resize factor (0.5 = 50% of original size)
IMAGE_RESIZE_FACTOR = 0.5

# Standard image size for processing
STANDARD_IMAGE_SIZE = (100, 100)


# ============================================================================
# FEATURE EXTRACTION CONFIGURATION
# ============================================================================

# LPQ window size (typically 3 for 3x3 neighborhood)
LPQ_WINDOW_SIZE = 3

# Feature vector dimension (output of LPQ)
LPQ_FEATURE_DIM = 256


# ============================================================================
# PCA CONFIGURATION
# ============================================================================

# Default number of PCA components
DEFAULT_PCA_COMPONENTS = 50

# Minimum PCA components (UI slider minimum)
MIN_PCA_COMPONENTS = 10

# Maximum PCA components (UI slider maximum)
MAX_PCA_COMPONENTS = 150

# Random state for reproducibility
RANDOM_STATE = 42


# ============================================================================
# KNN CLASSIFIER CONFIGURATION
# ============================================================================

# Default K value
DEFAULT_K_VALUE = 5

# Minimum K value (UI slider minimum)
MIN_K_VALUE = 1

# Maximum K value (UI slider maximum)
MAX_K_VALUE = 15

# Distance metric ('euclidean', 'manhattan', 'cosine', etc.)
DISTANCE_METRIC = 'euclidean'


# ============================================================================
# DATA SPLITTING CONFIGURATION
# ============================================================================

# Test set size (0.25 = 25%)
TEST_SIZE = 0.25

# Validation split enabled
USE_STRATIFIED_SPLIT = True


# ============================================================================
# UI CONFIGURATION
# ============================================================================

# Page title
APP_TITLE = "Face Recognition System"

# Page icon
APP_ICON = "👤"

# Layout mode ('wide', 'centered')
LAYOUT = "wide"

# Show advanced options
SHOW_ADVANCED_OPTIONS = False

# Enable dark mode
DARK_MODE = False


# ============================================================================
# CACHE CONFIGURATION
# ============================================================================

# Cache directory for downloaded datasets
CACHE_DIR = './lfw_data'

# Clear cache on restart
CLEAR_CACHE_ON_RESTART = False


# ============================================================================
# PERFORMANCE CONFIGURATION
# ============================================================================

# Number of workers for parallel processing (if applicable)
N_WORKERS = 4

# Verbose output
VERBOSE = True

# Maximum image upload size in MB
MAX_UPLOAD_SIZE_MB = 10


# ============================================================================
# FEATURE EXTRACTION OPTIONS
# ============================================================================

# Available feature extraction methods
FEATURE_METHODS = {
    'lpq': 'Local Phase Quantization',
    'hog': 'Histogram of Oriented Gradients',
    'sift': 'Scale-Invariant Feature Transform'
}

# Default feature method
DEFAULT_FEATURE_METHOD = 'lpq'


# ============================================================================
# CLASSIFIER OPTIONS
# ============================================================================

# Available classifiers
CLASSIFIERS = {
    'knn': 'K-Nearest Neighbors',
    'svm': 'Support Vector Machine',
    'rf': 'Random Forest'
}

# Default classifier
DEFAULT_CLASSIFIER = 'knn'


# ============================================================================
# DEBUG CONFIGURATION
# ============================================================================

# Enable debug logging
DEBUG = False

# Save intermediate results
SAVE_INTERMEDIATES = False

# Intermediate save directory
INTERMEDIATE_DIR = './debug_output'
