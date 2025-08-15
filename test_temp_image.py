#!/usr/bin/env python3
"""
Test script to check if the image in temp directory has cataract
"""

import os
import pickle
import cv2
import numpy as np
from skimage.feature import local_binary_pattern
from skimage import filters
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

def load_model_and_scaler():
    """Load the best SVM model and scaler"""
    try:
        # Load SVM model
        with open('saved_models/best_svm_model.pkl', 'rb') as f:
            model = pickle.load(f)
        
        # Load scaler
        with open('saved_models/feature_scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        
        # Load metadata for accuracy info
        with open('saved_models/model_metadata.pkl', 'rb') as f:
            metadata = pickle.load(f)
        
        return model, scaler, metadata
    
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None, None

def extract_features(image_path):
    """Extract features from the image (same as training)"""
    try:
        # Load image
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"Error: Could not load image {image_path}")
            return None
        
        print(f"✓ Image loaded successfully: {os.path.basename(image_path)}")
        print(f"  Original size: {img.shape}")
        
        # Resize to 64x64 (same as training)
        img = cv2.resize(img, (64, 64))
        img = img.astype(np.float32) / 255.0
        
        features = []
        
        # 1. Basic statistical features (6 features)
        features.extend([
            np.mean(img), np.std(img), np.var(img),
            np.min(img), np.max(img), np.median(img)
        ])
        
        # 2. Histogram features (16 features)
        hist, _ = np.histogram(img, bins=16, range=(0, 1))
        hist = hist / np.sum(hist)
        features.extend(hist)
        
        # 3. Local Binary Pattern features (26 features)
        radius = 3
        n_points = 8 * radius
        lbp = local_binary_pattern(img, n_points, radius, method='uniform')
        lbp_hist, _ = np.histogram(lbp.ravel(), bins=n_points + 2, range=(0, n_points + 2))
        lbp_hist = lbp_hist / np.sum(lbp_hist)
        features.extend(lbp_hist)
        
        # 4. Gradient features (3 features)
        grad_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        magnitude = np.sqrt(grad_x**2 + grad_y**2)
        features.extend([np.mean(magnitude), np.std(magnitude), np.max(magnitude)])
        
        # 5. Gabor filter features (8 features)
        angles = [0, 45, 90, 135]
        for angle in angles:
            real, _ = filters.gabor(img, frequency=0.1, theta=np.radians(angle))
            features.extend([np.mean(real), np.std(real)])
        
        # 6. Texture features (2 features)
        gray_img = (img * 255).astype(np.uint8)
        h, w = gray_img.shape
        diff_features = []
        
        # Horizontal differences
        for i in range(h):
            for j in range(w - 1):
                diff = abs(int(gray_img[i, j]) - int(gray_img[i, j + 1]))
                diff_features.append(diff)
        
        # Vertical differences
        for i in range(h - 1):
            for j in range(w):
                diff = abs(int(gray_img[i, j]) - int(gray_img[i + 1, j]))
                diff_features.append(diff)
        
        features.extend([np.mean(diff_features), np.std(diff_features)])
        
        # 7. Edge density feature (1 feature)
        edges = cv2.Canny(gray_img, 50, 150)
        edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        features.append(edge_density)
        
        print(f"✓ Features extracted: {len(features)} features")
        return np.array(features)
    
    except Exception as e:
        print(f"Error extracting features: {e}")
        return None

def predict_cataract(image_path):
    """Predict if the image has cataract"""
    print("="*60)
    print("CATARACT DETECTION TEST")
    print("="*60)
    
    # Load model
    print("Loading trained model...")
    model, scaler, metadata = load_model_and_scaler()
    if model is None:
        return
    
    print(f"✓ Model loaded successfully (Accuracy: {metadata['best_accuracy']:.2%})")
    
    # Extract features
    print(f"\nAnalyzing image: {image_path}")
    features = extract_features(image_path)
    if features is None:
        return
    
    # Ensure correct number of features
    if len(features) != 62:
        print(f"Warning: Expected 62 features, got {len(features)}")
        return
    
    # Reshape and scale features
    features = features.reshape(1, -1)
    features_scaled = scaler.transform(features)
    
    # Make prediction
    print("\nMaking prediction...")
    prediction = model.predict(features_scaled)[0]
    probabilities = model.predict_proba(features_scaled)[0]
    
    # Display results
    print("\n" + "="*60)
    print("PREDICTION RESULTS")
    print("="*60)
    
    result = "CATARACT DETECTED" if prediction == 1 else "NORMAL EYE"
    confidence = probabilities[1] if prediction == 1 else probabilities[0]
    
    print(f"Image: {os.path.basename(image_path)}")
    print(f"Prediction: {result}")
    print(f"Confidence: {confidence:.2%}")
    print(f"\nDetailed Probabilities:")
    print(f"  Normal Eye:  {probabilities[0]:.4f} ({probabilities[0]*100:.2f}%)")
    print(f"  Cataract:    {probabilities[1]:.4f} ({probabilities[1]*100:.2f}%)")
    
    # Add interpretation
    print(f"\nInterpretation:")
    if prediction == 1:
        if confidence > 0.9:
            print("  🔴 HIGH CONFIDENCE: Strong indication of cataract")
        elif confidence > 0.7:
            print("  🟡 MODERATE CONFIDENCE: Likely cataract, recommend clinical evaluation")
        else:
            print("  🟡 LOW CONFIDENCE: Possible cataract, further examination needed")
    else:
        if confidence > 0.9:
            print("  🟢 HIGH CONFIDENCE: Eye appears normal")
        elif confidence > 0.7:
            print("  🟢 MODERATE CONFIDENCE: Likely normal, but monitor if symptoms present")
        else:
            print("  🟡 LOW CONFIDENCE: Unclear result, recommend professional examination")
    
    print(f"\nNote: This is an AI prediction with {metadata['best_accuracy']:.1%} accuracy.")
    print("Always consult with a medical professional for proper diagnosis.")

if __name__ == "__main__":
    # Test the image in temp directory
    image_path = "temp/2.jpg"
    
    if os.path.exists(image_path):
        predict_cataract(image_path)
    else:
        print(f"Error: Image not found at {image_path}")
        print("Available files in temp directory:")
        if os.path.exists("temp"):
            files = os.listdir("temp")
            for file in files:
                print(f"  - {file}")
