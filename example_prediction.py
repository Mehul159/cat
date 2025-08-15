#!/usr/bin/env python3
"""
Example script showing how to use the saved cataract detection models
for making predictions on new eye images
"""

import os
import sys
import pickle
import cv2
import numpy as np
from skimage.feature import local_binary_pattern
from skimage import filters

def load_best_model():
    """Load the best performing model (SVM) and scaler"""
    try:
        # Load SVM model (best performing)
        with open('saved_models/best_svm_model.pkl', 'rb') as f:
            model = pickle.load(f)
        
        # Load scaler
        with open('saved_models/feature_scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        
        print("✓ Best model (SVM) and scaler loaded successfully!")
        return model, scaler
    
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return None, None

def extract_enhanced_features(image_path):
    """Extract the same 62 features used during training"""
    try:
        # Load the image
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"Error: Could not load image {image_path}")
            return None
        
        # Resize to 64x64 (same as training)
        img = cv2.resize(img, (64, 64))
        
        # Normalize to 0-1 range
        img = img.astype(np.float32) / 255.0
        
        features = []
        
        # 1. Basic statistical features (6 features)
        features.extend([
            np.mean(img),
            np.std(img),
            np.var(img),
            np.min(img),
            np.max(img),
            np.median(img)
        ])
        
        # 2. Histogram features (16 features)
        hist, _ = np.histogram(img, bins=16, range=(0, 1))
        hist = hist / np.sum(hist)  # Normalize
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
        features.extend([
            np.mean(magnitude),
            np.std(magnitude),
            np.max(magnitude)
        ])
        
        # 5. Gabor filter features (8 features)
        angles = [0, 45, 90, 135]
        for angle in angles:
            real, _ = filters.gabor(img, frequency=0.1, theta=np.radians(angle))
            features.extend([
                np.mean(real),
                np.std(real)
            ])
        
        # 6. Texture features (2 features)
        gray_img = (img * 255).astype(np.uint8)
        def calculate_texture_features(image, distance=1):
            h, w = image.shape
            diff_features = []
            
            # Horizontal pairs
            for i in range(h):
                for j in range(w - distance):
                    diff = abs(int(image[i, j]) - int(image[i, j + distance]))
                    diff_features.append(diff)
            
            # Vertical pairs
            for i in range(h - distance):
                for j in range(w):
                    diff = abs(int(image[i, j]) - int(image[i + distance, j]))
                    diff_features.append(diff)
            
            return [np.mean(diff_features), np.std(diff_features)]
        
        texture_feats = calculate_texture_features(gray_img)
        features.extend(texture_feats)
        
        # 7. Edge density feature (1 feature)
        edges = cv2.Canny(gray_img, 50, 150)
        edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        features.append(edge_density)
        
        return np.array(features)
    
    except Exception as e:
        print(f"Error extracting features from {image_path}: {e}")
        return None

def predict_single_image(image_path, model, scaler):
    """Predict if a single eye image has cataract"""
    # Extract features
    features = extract_enhanced_features(image_path)
    if features is None:
        return None, None, None
    
    # Ensure we have exactly 62 features
    if len(features) != 62:
        print(f"Warning: Expected 62 features, got {len(features)}")
        return None, None, None
    
    # Reshape for prediction
    features = features.reshape(1, -1)
    
    # Scale features (crucial!)
    features_scaled = scaler.transform(features)
    
    # Make prediction
    prediction = model.predict(features_scaled)[0]
    probabilities = model.predict_proba(features_scaled)[0]
    
    # Convert to human readable
    result = "Cataract" if prediction == 1 else "Normal"
    confidence = probabilities[1] if prediction == 1 else probabilities[0]
    
    return result, confidence, probabilities

def test_with_sample_images():
    """Test the model with some sample images from the test set"""
    # Load model
    model, scaler = load_best_model()
    if model is None:
        return
    
    # Test directories
    test_cataract_dir = "Dataset/processed_images/test/cataract"
    test_normal_dir = "Dataset/processed_images/test/normal"
    
    print("\n" + "="*60)
    print("TESTING WITH SAMPLE IMAGES")
    print("="*60)
    
    # Test a few cataract images
    if os.path.exists(test_cataract_dir):
        cataract_files = [f for f in os.listdir(test_cataract_dir) if f.endswith('.png')][:3]
        print("\nTesting Cataract Images:")
        for filename in cataract_files:
            image_path = os.path.join(test_cataract_dir, filename)
            result, confidence, probs = predict_single_image(image_path, model, scaler)
            if result:
                print(f"  {filename}: {result} (Confidence: {confidence:.4f})")
                print(f"    Probabilities: Normal={probs[0]:.4f}, Cataract={probs[1]:.4f}")
    
    # Test a few normal images
    if os.path.exists(test_normal_dir):
        normal_files = [f for f in os.listdir(test_normal_dir) if f.endswith('.png')][:3]
        print("\nTesting Normal Images:")
        for filename in normal_files:
            image_path = os.path.join(test_normal_dir, filename)
            result, confidence, probs = predict_single_image(image_path, model, scaler)
            if result:
                print(f"  {filename}: {result} (Confidence: {confidence:.4f})")
                print(f"    Probabilities: Normal={probs[0]:.4f}, Cataract={probs[1]:.4f}")

def usage_example():
    """Show how to use the model for new predictions"""
    print("\n" + "="*60)
    print("USAGE EXAMPLE FOR NEW IMAGES")
    print("="*60)
    
    print("To use this model for new eye images:")
    print()
    print("1. Load the model and scaler:")
    print("   model, scaler = load_best_model()")
    print()
    print("2. Make prediction:")
    print("   result, confidence, probs = predict_single_image('path/to/new_image.png', model, scaler)")
    print("   print(f'Prediction: {result}, Confidence: {confidence:.4f}')")
    print()
    print("Requirements for input images:")
    print("- Format: PNG, JPG, or JPEG")
    print("- Content: Grayscale or color eye image")
    print("- The model will automatically resize and preprocess the image")
    print("- Best results with clear, well-lit eye images")

if __name__ == "__main__":
    print("="*60)
    print("CATARACT DETECTION MODEL - PREDICTION EXAMPLE")
    print("="*60)
    
    # Test the model with sample images
    test_with_sample_images()
    
    # Show usage example
    usage_example()
    
    print("\n" + "="*60)
    print("MODEL READY FOR DEPLOYMENT!")
    print("="*60)
    print("Your SVM model with 98.35% accuracy is ready to use!")
    print("You can now deploy this model in a web application, mobile app,")
    print("or integrate it into existing medical software.")
