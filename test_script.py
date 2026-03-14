"""
Development/Testing Script for Face Recognition System
Use this to test components without the web interface
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns

from feature_extraction import (
    FaceRecognitionModel,
    extract_lpq_features,
)


def test_lpq_extraction():
    """Test LPQ feature extraction"""
    print("\n" + "="*60)
    print("Testing LPQ Feature Extraction")
    print("="*60)
    
    # Load sample data
    faces_dataset = fetch_lfw_people(min_faces_per_person=50, resize=0.5)
    sample_image = faces_dataset.images[0]
    
    print(f"Sample image shape: {sample_image.shape}")
    
    # Extract features
    features = extract_lpq_features(sample_image)
    print(f"Extracted features shape: {features.shape}")
    print(f"Feature statistics: min={features.min():.4f}, max={features.max():.4f}, mean={features.mean():.4f}")
    
    return True


def test_model_training():
    """Test model training and evaluation"""
    print("\n" + "="*60)
    print("Testing Model Training and Evaluation")
    print("="*60)
    
    # Load dataset
    print("Loading LFW dataset...")
    faces_dataset = fetch_lfw_people(min_faces_per_person=50, resize=0.5)
    
    # Limit to 10 people for quick testing
    unique_people = np.unique(faces_dataset.target)[:10]
    mask = np.isin(faces_dataset.target, unique_people)
    X = faces_dataset.data[mask]
    y = faces_dataset.target[mask]
    target_names = faces_dataset.target_names[unique_people]
    
    print(f"Dataset shape: {X.shape}")
    print(f"Number of people: {len(unique_people)}")
    
    # Extract features
    print("Extracting LPQ features...")
    X_lpq = []
    for i, img_flat in enumerate(X):
        img_2d = img_flat.reshape(faces_dataset.images.shape[1:])
        features = extract_lpq_features(img_2d)
        X_lpq.append(features)
        if (i + 1) % 50 == 0:
            print(f"  Processed {i+1}/{len(X)} images")
    
    X_lpq = np.array(X_lpq)
    print(f"Features extracted: {X_lpq.shape}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_lpq, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train set: {X_train.shape}, Test set: {X_test.shape}")
    
    # Train model
    print("Training KNN model with PCA...")
    model = FaceRecognitionModel(n_components=30, k_neighbors=5)
    train_acc = model.train(X_train, y_train)
    
    print(f"Training accuracy: {train_acc:.2%}")
    
    # Evaluate
    metrics = model.evaluate(X_test, y_test)
    print(f"Test accuracy: {metrics['accuracy']:.2%}")
    
    # Print classification report
    print("\nClassification Report:")
    print(metrics['classification_report'])
    
    return model, X_test, y_test, target_names


def visualize_confusion_matrix(model, X_test, y_test, target_names):
    """Visualize confusion matrix"""
    print("\n" + "="*60)
    print("Visualizing Confusion Matrix")
    print("="*60)
    
    y_pred = model.predict(X_test)
    conf_matrix = confusion_matrix(y_test, y_pred)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title('Confusion Matrix')
    
    # Try to set labels if not too many
    if len(target_names) <= 15:
        ax.set_xticklabels(target_names, rotation=45)
        ax.set_yticklabels(target_names, rotation=0)
    
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
    print("Confusion matrix saved as 'confusion_matrix.png'")
    plt.show()


def test_different_k_values(model, X_test, y_test):
    """Test model accuracy with different k values"""
    print("\n" + "="*60)
    print("Testing Different K Values")
    print("="*60)
    
    k_values = [1, 3, 5, 7, 9, 11, 15]
    accuracies = []
    
    for k in k_values:
        model.update_k(k)
        model.knn.fit(model.pca.transform(st.session_state.X_train), st.session_state.y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        accuracies.append(acc)
        print(f"k={k:2d}: Accuracy = {acc:.2%}")
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(k_values, accuracies, marker='o', linewidth=2, markersize=8)
    ax.set_xlabel('K Value')
    ax.set_ylabel('Accuracy')
    ax.set_title('Accuracy vs K Value')
    ax.grid(True, alpha=0.3)
    ax.set_xticks(k_values)
    
    plt.tight_layout()
    plt.savefig('k_value_comparison.png', dpi=150)
    print("K value comparison saved as 'k_value_comparison.png'")
    plt.show()


def main():
    """Run all tests"""
    print("\n" + "="*60)
    print("Face Recognition System - Development Test Suite")
    print("="*60)
    
    # Test 1: LPQ extraction
    try:
        test_lpq_extraction()
        print("✓ LPQ extraction test passed")
    except Exception as e:
        print(f"✗ LPQ extraction test failed: {e}")
        return
    
    # Test 2: Model training
    try:
        model, X_test, y_test, target_names = test_model_training()
        print("✓ Model training test passed")
    except Exception as e:
        print(f"✗ Model training test failed: {e}")
        return
    
    # Test 3: Confusion matrix
    try:
        visualize_confusion_matrix(model, X_test, y_test, target_names)
        print("✓ Confusion matrix visualization passed")
    except Exception as e:
        print(f"✗ Confusion matrix visualization failed: {e}")
    
    print("\n" + "="*60)
    print("All tests completed!")
    print("="*60)


if __name__ == "__main__":
    main()
