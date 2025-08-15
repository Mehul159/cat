
import cv2
import numpy as np
import pickle
from skimage.feature import local_binary_pattern
from skimage import filters

def load_models(models_dir="saved_models"):
    """Load all saved models and scaler"""
    with open(f"{models_dir}/best_svm_model.pkl", 'rb') as f:
        svm_model = pickle.load(f)
    
    with open(f"{models_dir}/best_rf_model.pkl", 'rb') as f:
        rf_model = pickle.load(f)
    
    with open(f"{models_dir}/ensemble_model.pkl", 'rb') as f:
        ensemble_model = pickle.load(f)
    
    with open(f"{models_dir}/feature_scaler.pkl", 'rb') as f:
        scaler = pickle.load(f)
    
    with open(f"{models_dir}/model_metadata.pkl", 'rb') as f:
        metadata = pickle.load(f)
    
    return svm_model, rf_model, ensemble_model, scaler, metadata

def extract_enhanced_features(image_path):
    """Extract features from a single image - same as training"""
    try:
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        
        img = cv2.resize(img, (64, 64))
        img = img.astype(np.float32) / 255.0
        
        features = []
        
        # Basic statistical features
        features.extend([
            np.mean(img), np.std(img), np.var(img),
            np.min(img), np.max(img), np.median(img)
        ])
        
        # Histogram features
        hist, _ = np.histogram(img, bins=16, range=(0, 1))
        hist = hist / np.sum(hist)
        features.extend(hist)
        
        # LBP features
        radius = 3
        n_points = 8 * radius
        lbp = local_binary_pattern(img, n_points, radius, method='uniform')
        lbp_hist, _ = np.histogram(lbp.ravel(), bins=n_points + 2, range=(0, n_points + 2))
        lbp_hist = lbp_hist / np.sum(lbp_hist)
        features.extend(lbp_hist)
        
        # Gradient features
        grad_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        magnitude = np.sqrt(grad_x**2 + grad_y**2)
        features.extend([np.mean(magnitude), np.std(magnitude), np.max(magnitude)])
        
        # Gabor filter responses
        angles = [0, 45, 90, 135]
        for angle in angles:
            real, _ = filters.gabor(img, frequency=0.1, theta=np.radians(angle))
            features.extend([np.mean(real), np.std(real)])
        
        # Texture features
        gray_img = (img * 255).astype(np.uint8)
        def calculate_texture_features(image, distance=1):
            h, w = image.shape
            features = []
            for i in range(h):
                for j in range(w - distance):
                    diff = abs(int(image[i, j]) - int(image[i, j + distance]))
                    features.append(diff)
            for i in range(h - distance):
                for j in range(w):
                    diff = abs(int(image[i, j]) - int(image[i + distance, j]))
                    features.append(diff)
            return [np.mean(features), np.std(features)]
        
        texture_feats = calculate_texture_features(gray_img)
        features.extend(texture_feats)
        
        # Edge density
        edges = cv2.Canny(gray_img, 50, 150)
        edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        features.append(edge_density)
        
        return np.array(features)
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None

def predict_cataract(image_path, models_dir="saved_models", model_type="svm"):
    """Predict if an eye image has cataract"""
    # Load models
    svm_model, rf_model, ensemble_model, scaler, metadata = load_models(models_dir)
    
    # Extract features
    features = extract_enhanced_features(image_path)
    if features is None:
        return None, None
    
    # Reshape for prediction
    features = features.reshape(1, -1)
    
    # Scale features
    features_scaled = scaler.transform(features)
    
    # Make prediction based on model type
    if model_type.lower() == "svm":
        prediction = svm_model.predict(features_scaled)[0]
        probability = svm_model.predict_proba(features_scaled)[0]
    elif model_type.lower() == "rf":
        prediction = rf_model.predict(features_scaled)[0]
        probability = rf_model.predict_proba(features_scaled)[0]
    elif model_type.lower() == "ensemble":
        prediction = ensemble_model.predict(features_scaled)[0]
        probability = ensemble_model.predict_proba(features_scaled)[0]
    else:
        raise ValueError("model_type must be 'svm', 'rf', or 'ensemble'")
    
    # Convert to human readable
    result = "Cataract" if prediction == 1 else "Normal"
    confidence = probability[1] if prediction == 1 else probability[0]
    
    return result, confidence

# Example usage:
if __name__ == "__main__":
    # Example prediction
    # result, confidence = predict_cataract("path/to/your/image.png", model_type="svm")
    # print(f"Prediction: {result}, Confidence: {confidence:.4f}")
    pass
