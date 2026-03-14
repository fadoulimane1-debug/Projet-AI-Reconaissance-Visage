"""
Face Recognition Web Application
Built with Streamlit, LPQ Feature Extraction, PCA, and KNN Classifier
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import cv2
from PIL import Image
import io
import time
from pathlib import Path

from feature_extraction import (
    FaceRecognitionModel,
    extract_lpq_features,
    load_and_preprocess_image
)


# Configure Streamlit page
st.set_page_config(
    page_title="Face Recognition System",
    page_icon="👤",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("👤 Face Recognition System")
st.markdown("Deep learning at your fingertips: Upload a face image and identify the person!")


# Initialize session state
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
if 'model' not in st.session_state:
    st.session_state.model = None
if 'X_train' not in st.session_state:
    st.session_state.X_train = None
if 'X_test' not in st.session_state:
    st.session_state.X_test = None
if 'y_train' not in st.session_state:
    st.session_state.y_train = None
if 'y_test' not in st.session_state:
    st.session_state.y_test = None
if 'target_names' not in st.session_state:
    st.session_state.target_names = None
if 'faces_dataset' not in st.session_state:
    st.session_state.faces_dataset = None
if 'K_value' not in st.session_state:
    st.session_state.K_value = 5


# ============================================================================
# SIDEBAR - Configuration and Model Training
# ============================================================================
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Number of people to use
    n_people = st.slider(
        "Number of people in dataset:",
        min_value=10,
        max_value=70,
        value=20,
        step=5,
        help="More people = richer dataset but longer training"
    )
    
    # Minimum images per person
    min_images = st.slider(
        "Minimum images per person:",
        min_value=20,
        max_value=100,
        value=50,
        step=10
    )
    
    # PCA components
    n_components = st.slider(
        "PCA components:",
        min_value=10,
        max_value=150,
        value=50,
        step=10,
        help="More components = more detail but slower computation"
    )
    
    # K value for KNN
    k_value = st.slider(
        "KNN k value:",
        min_value=1,
        max_value=15,
        value=5,
        step=1,
        help="Number of nearest neighbors to consider"
    )
    st.session_state.K_value = k_value
    
    st.markdown("---")
    
    # Load and train button
    if st.button("🚀 Load Data & Train Model", use_container_width=True):
        st.session_state.button_pressed = True


# ============================================================================
# MAIN CONTENT - Data Loading and Model Training
# ============================================================================

# Only proceed if button was pressed
if hasattr(st.session_state, 'button_pressed') and st.session_state.button_pressed:
    st.markdown("---")
    
    with st.spinner("Loading LFW dataset... This may take a minute."):
        try:
            # Load LFW dataset
            faces_dataset = fetch_lfw_people(
                min_faces_per_person=min_images,
                resize=0.5,
                data_home='./lfw_data'
            )
            
            # Filter to desired number of people
            unique_people, counts = np.unique(faces_dataset.target, return_counts=True)
            if len(unique_people) > n_people:
                selected_people = unique_people[:n_people]
                mask = np.isin(faces_dataset.target, selected_people)
                X = faces_dataset.data[mask]
                y = faces_dataset.target[mask]
                target_names = faces_dataset.target_names[selected_people]
            else:
                X = faces_dataset.data
                y = faces_dataset.target
                target_names = faces_dataset.target_names
                n_people = len(unique_people)
            
            st.session_state.faces_dataset = faces_dataset
            
            # Display dataset info
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Images", X.shape[0])
            with col2:
                st.metric("Image Dimensions", f"{faces_dataset.images.shape[1]}×{faces_dataset.images.shape[2]}")
            with col3:
                st.metric("Feature Dim", X.shape[1])
            with col4:
                st.metric("People", n_people)
            
            # Show sample images
            st.subheader("📸 Sample Faces from Dataset")
            sample_indices = np.random.choice(len(X), min(12, len(X)), replace=False)
            
            fig, axes = plt.subplots(3, 4, figsize=(12, 9))
            axes = axes.ravel()
            
            for idx, ax in enumerate(axes):
                if idx < len(sample_indices):
                    img_idx = sample_indices[idx]
                    person_name = target_names[y[img_idx]]
                    
                    # Reshape back to 2D image
                    img_shape = faces_dataset.images.shape[1:]
                    img = X[img_idx].reshape(img_shape)
                    
                    ax.imshow(img, cmap='gray')
                    ax.set_title(person_name, fontsize=10)
                    ax.axis('off')
                else:
                    ax.axis('off')
            
            plt.tight_layout()
            st.pyplot(fig)
            
        except Exception as e:
            st.error(f"Error loading dataset: {str(e)}")
            st.stop()
    
    with st.spinner("Extracting LPQ features... This takes a while."):
        try:
            # Extract LPQ features
            st.info("🔄 Processing {} images...".format(X.shape[0]))
            
            X_lpq = []
            img_shape = faces_dataset.images.shape[1:]
            
            # Create progress bar
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for i, img_flat in enumerate(X):
                # Reshape back to 2D image
                img_2d = img_flat.reshape(img_shape)
                
                # Extract LPQ features
                features = extract_lpq_features(img_2d, window_size=3)
                X_lpq.append(features)
                
                # Update progress
                progress = (i + 1) / len(X)
                progress_bar.progress(progress)
                status_text.text(f"Processed {i+1}/{len(X)} images")
            
            progress_bar.empty()
            status_text.empty()
            
            X_lpq = np.array(X_lpq)
            st.success(f"✅ Extracted LPQ features: {X_lpq.shape}")
            
        except Exception as e:
            st.error(f"Error extracting features: {str(e)}")
            st.stop()
    
    with st.spinner("Splitting data and training model..."):
        try:
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X_lpq, y, test_size=0.25, random_state=42, stratify=y
            )
            
            # Store in session
            st.session_state.X_train = X_train
            st.session_state.X_test = X_test
            st.session_state.y_train = y_train
            st.session_state.y_test = y_test
            st.session_state.target_names = target_names
            
            # Train model
            model = FaceRecognitionModel(n_components=n_components, k_neighbors=k_value)
            train_acc = model.train(X_train, y_train)
            
            # Store model
            st.session_state.model = model
            st.session_state.model_trained = True
            
            st.success("✅ Model trained successfully!")
            
            # Display training info
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Training Accuracy", f"{train_acc:.2%}")
            with col2:
                st.metric("Test Set Size", len(X_test))
            
        except Exception as e:
            st.error(f"Error during training: {str(e)}")
            st.stop()


# ============================================================================
# MODEL EVALUATION SECTION
# ============================================================================
if st.session_state.model_trained:
    st.markdown("---")
    st.header("📊 Model Evaluation")
    
    # Update K value if changed
    if st.session_state.K_value != st.session_state.model.k_neighbors:
        st.session_state.model.knn.set_params(n_neighbors=st.session_state.K_value)
        st.session_state.model.k_neighbors = st.session_state.K_value
    
    # Evaluate on test set
    try:
        metrics = st.session_state.model.evaluate(
            st.session_state.X_test,
            st.session_state.y_test
        )
        
        # Display metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Test Accuracy", f"{metrics['accuracy']:.2%}")
        with col2:
            st.metric("Train Accuracy", f"{accuracy_score(st.session_state.y_train, st.session_state.model.predict(st.session_state.X_train)):.2%}")
        with col3:
            st.metric("K Value", st.session_state.K_value)
        
        # Confusion Matrix
        st.subheader("Confusion Matrix")
        conf_matrix = metrics['confusion_matrix']
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            conf_matrix,
            xticklabels=st.session_state.target_names,
            yticklabels=st.session_state.target_names,
            annot=False,
            fmt='d',
            cmap='Blues',
            ax=ax,
            cbar_kws={'label': 'Count'}
        )
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title('Confusion Matrix')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        st.pyplot(fig)
        
        # Classification report
        with st.expander("📋 Detailed Classification Report"):
            st.text(metrics['classification_report'])
        
    except Exception as e:
        st.error(f"Error during evaluation: {str(e)}")


# ============================================================================
# FACE RECOGNITION - UPLOAD AND PREDICT
# ============================================================================
if st.session_state.model_trained:
    st.markdown("---")
    st.header("🔍 Face Recognition - Upload & Predict")
    
    # File upload
    uploaded_file = st.file_uploader(
        "Upload a face image",
        type=['jpg', 'jpeg', 'png', 'gif', 'bmp'],
        help="Upload an image containing a face"
    )
    
    if uploaded_file is not None:
        try:
            # Load image
            image = Image.open(uploaded_file)
            image_array = np.array(image)
            
            # Display uploaded image
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Uploaded Image")
                st.image(image, use_column_width=True, caption="Input Image")
            
            # Preprocess image
            with col2:
                st.subheader("Processed Image")
                processed_img = load_and_preprocess_image(image_array, size=(100, 100))
                st.image(processed_img, use_column_width=True, cmap='gray', caption="Preprocessed (100×100)")
            
            # Extract features
            st.info("🔄 Extracting features...")
            features = extract_lpq_features(processed_img, window_size=3)
            st.success("✅ Features extracted")
            
            # Make prediction
            st.info("🤔 Making prediction...")
            
            prediction = st.session_state.model.predict(features.reshape(1, -1))[0]
            predicted_name = st.session_state.target_names[prediction]
            
            # Get distances to nearest neighbors
            distances, indices = st.session_state.model.predict_proba(features.reshape(1, -1))
            
            # Display prediction
            st.success(f"✅ Prediction Complete!")
            st.markdown(f"### Predicted Person: **{predicted_name}**")
            
            # Show confidence scores
            st.subheader("🎯 Confidence Scores (Nearest Neighbors)")
            
            confidence_data = []
            for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
                neighbor_name = st.session_state.target_names[st.session_state.y_test[idx]]
                confidence = 1 / (1 + dist)  # Convert distance to confidence score
                confidence_data.append({
                    'Rank': i + 1,
                    'Person': neighbor_name,
                    'Distance': f"{dist:.4f}",
                    'Confidence': f"{confidence:.2%}"
                })
            
            conf_df = pd.DataFrame(confidence_data)
            st.dataframe(conf_df, use_container_width=True)
            
            # Visualization of confidence
            fig, ax = plt.subplots(figsize=(10, 5))
            neighbors = [st.session_state.target_names[st.session_state.y_test[idx]] for idx in indices[0]]
            confidence_scores = [1 / (1 + d) for d in distances[0]]
            
            ax.barh(range(len(neighbors)), confidence_scores, color='steelblue')
            ax.set_yticks(range(len(neighbors)))
            ax.set_yticklabels(neighbors)
            ax.set_xlabel('Confidence Score')
            ax.set_title(f'Top {st.session_state.K_value} Nearest Neighbors')
            ax.invert_yaxis()
            
            plt.tight_layout()
            st.pyplot(fig)
            
        except Exception as e:
            st.error(f"Error during prediction: {str(e)}")


# ============================================================================
# FOOTER
# ============================================================================
st.markdown("---")
st.markdown("""
### 📚 Technical Details

**Features Used:** Local Phase Quantization (LPQ)
- Robust to blur and lighting changes
- Captures texture information from face images
- Creates 256-dimensional feature vectors

**Dimensionality Reduction:** Principal Component Analysis (PCA)
- Reduces feature dimensionality while preserving variance
- Speeds up classification and reduces noise

**Classifier:** K-Nearest Neighbors (KNN)
- Simple yet effective classifier
- Distance-based: Euclidean metric
- Parameter k adjustable for accuracy tuning

### 📖 How to Use
1. Configure the model parameters in the sidebar
2. Click "Load Data & Train Model" to train
3. View evaluation metrics and confusion matrix
4. Upload a face image and get predictions
5. Adjust k value to see accuracy changes
""")

st.markdown("---")
st.markdown("Built with ❤️ using Streamlit | Face Recognition System")
