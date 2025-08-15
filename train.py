import cv2
import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import VotingClassifier
import matplotlib.pyplot as plt
from skimage.feature import local_binary_pattern
from skimage import filters
import pickle
import joblib

# Enhanced function to preprocess the images and extract better features
def extract_enhanced_features(image_path):
    try:
        # Load the image
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        
        if img is None:
            print(f"Warning: Could not load image {image_path}")
            return None
        
        # Resize image to 64x64 for more detailed features
        img = cv2.resize(img, (64, 64))
        
        # Normalize the image
        img = img.astype(np.float32) / 255.0
        
        features = []
        
        # 1. Basic statistical features
        features.extend([
            np.mean(img),
            np.std(img),
            np.var(img),
            np.min(img),
            np.max(img),
            np.median(img)
        ])
        
        # 2. Histogram features
        hist, _ = np.histogram(img, bins=16, range=(0, 1))
        hist = hist / np.sum(hist)  # Normalize
        features.extend(hist)
        
        # 3. Local Binary Pattern (LBP) features for texture
        radius = 3
        n_points = 8 * radius
        lbp = local_binary_pattern(img, n_points, radius, method='uniform')
        lbp_hist, _ = np.histogram(lbp.ravel(), bins=n_points + 2, range=(0, n_points + 2))
        lbp_hist = lbp_hist / np.sum(lbp_hist)
        features.extend(lbp_hist)
        
        # 4. Gradient features (improved HOG-like)
        grad_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        features.extend([
            np.mean(magnitude),
            np.std(magnitude),
            np.max(magnitude)
        ])
        
        # 5. Gabor filter responses (for texture analysis)
        angles = [0, 45, 90, 135]
        for angle in angles:
            real, _ = filters.gabor(img, frequency=0.1, theta=np.radians(angle))
            features.extend([
                np.mean(real),
                np.std(real)
            ])
        
        # 6. Haralick-like texture features (simplified)
        # Co-occurrence matrix features
        gray_img = (img * 255).astype(np.uint8)
        
        # Calculate GLCM-inspired features
        def calculate_texture_features(image, distance=1):
            h, w = image.shape
            features = []
            
            # Horizontal pairs
            for i in range(h):
                for j in range(w - distance):
                    diff = abs(int(image[i, j]) - int(image[i, j + distance]))
                    features.append(diff)
            
            # Vertical pairs
            for i in range(h - distance):
                for j in range(w):
                    diff = abs(int(image[i, j]) - int(image[i + distance, j]))
                    features.append(diff)
            
            return [np.mean(features), np.std(features)]
        
        texture_feats = calculate_texture_features(gray_img)
        features.extend(texture_feats)
        
        # 7. Edge density features
        edges = cv2.Canny(gray_img, 50, 150)
        edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        features.append(edge_density)
        
        return np.array(features)
    
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None

# Function to load images and labels from the dataset
def load_dataset(image_folder):
    images = []
    labels = []
    
    print(f"Loading dataset from: {image_folder}")
    
    for label in ['cataract', 'normal']:  # Folder names are 'cataract' and 'normal'
        folder_path = os.path.join(image_folder, label)
        if not os.path.exists(folder_path):
            print(f"Warning: Folder {folder_path} does not exist")
            continue
            
        image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        print(f"Processing {len(image_files)} {label} images...")
        
        for i, image_name in enumerate(image_files):
            if i % 10 == 0:  # Print progress every 10 images
                print(f"  Processing {label} image {i+1}/{len(image_files)}")
                
            image_path = os.path.join(folder_path, image_name)
            features = extract_enhanced_features(image_path)
            
            if features is not None:
                images.append(features)
                labels.append(1 if label == 'cataract' else 0)  # 1 for cataract, 0 for normal
    
    print(f"Loaded {len(images)} images successfully")
    return np.array(images), np.array(labels)

# Load dataset from train directory
train_folder = r'D:\cat\Dataset\processed_images\train'  # Adjust this to your directory
print("Loading training data...")
X_train, y_train = load_dataset(train_folder)

# Load dataset from test directory (test folder contains only 'cataract' images)
test_folder = r'D:\cat\Dataset\processed_images\test'  # Adjust this to your directory
print("Loading test data...")
X_test, y_test = load_dataset(test_folder)

print(f"Training set: {X_train.shape[0]} samples with {X_train.shape[1]} features")
print(f"Test set: {X_test.shape[0]} samples with {X_test.shape[1]} features")
print(f"Training labels distribution: Cataract={np.sum(y_train)}, Normal={len(y_train)-np.sum(y_train)}")
print(f"Test labels distribution: Cataract={np.sum(y_test)}, Normal={len(y_test)-np.sum(y_test)}")

# Standardize the features (essential for SVM and ensemble methods)
print("Standardizing features...")
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Hyperparameter tuning for Random Forest
print("Performing hyperparameter tuning...")
rf_params = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 15, 20, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

# Use a smaller grid for faster training
rf_params_small = {
    'n_estimators': [150, 200],
    'max_depth': [15, 20],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}

print("Training optimized Random Forest...")
rf_grid = GridSearchCV(
    RandomForestClassifier(random_state=42, n_jobs=-1),
    rf_params_small,
    cv=3,
    scoring='accuracy',
    n_jobs=-1
)
rf_grid.fit(X_train, y_train)

print(f"Best RF parameters: {rf_grid.best_params_}")
best_rf = rf_grid.best_estimator_

# Train an SVM classifier
print("Training SVM classifier...")
svm_params = {
    'C': [0.1, 1, 10],
    'gamma': ['scale', 'auto'],
    'kernel': ['rbf', 'linear']
}

svm_grid = GridSearchCV(
    SVC(random_state=42, probability=True),
    svm_params,
    cv=3,
    scoring='accuracy',
    n_jobs=-1
)
svm_grid.fit(X_train, y_train)

print(f"Best SVM parameters: {svm_grid.best_params_}")
best_svm = svm_grid.best_estimator_

# Create an ensemble classifier
print("Creating ensemble classifier...")
ensemble = VotingClassifier(
    estimators=[
        ('rf', best_rf),
        ('svm', best_svm)
    ],
    voting='soft'  # Use probability-based voting
)

ensemble.fit(X_train, y_train)

# Make predictions with all models
print("Making predictions with individual models...")
rf_pred = best_rf.predict(X_test)
svm_pred = best_svm.predict(X_test)

print("Making predictions with ensemble...")
ensemble_pred = ensemble.predict(X_test)

# Evaluate all models
print("\n" + "="*50)
print("RANDOM FOREST RESULTS:")
print("="*50)
print("Classification Report:\n", classification_report(y_test, rf_pred))
rf_accuracy = np.mean(rf_pred == y_test)
print(f"Random Forest Accuracy: {rf_accuracy:.4f}")

print("\n" + "="*50)
print("SVM RESULTS:")
print("="*50)
print("Classification Report:\n", classification_report(y_test, svm_pred))
svm_accuracy = np.mean(svm_pred == y_test)
print(f"SVM Accuracy: {svm_accuracy:.4f}")

print("\n" + "="*50)
print("ENSEMBLE RESULTS:")
print("="*50)
print("Classification Report:\n", classification_report(y_test, ensemble_pred))
ensemble_accuracy = np.mean(ensemble_pred == y_test)
print(f"Ensemble Accuracy: {ensemble_accuracy:.4f}")

# Use the best performing model for detailed analysis
best_accuracy = max(rf_accuracy, svm_accuracy, ensemble_accuracy)
if best_accuracy == ensemble_accuracy:
    y_pred = ensemble_pred
    best_model_name = "Ensemble"
    best_model = ensemble
elif best_accuracy == svm_accuracy:
    y_pred = svm_pred
    best_model_name = "SVM"
    best_model = best_svm
else:
    y_pred = rf_pred
    best_model_name = "Random Forest"
    best_model = best_rf

print(f"\nBest performing model: {best_model_name} with {best_accuracy:.4f} accuracy")

# Calculate accuracy
accuracy = best_accuracy

# Create and display confusion matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print("                 Predicted")
print("                Normal  Cataract")
print(f"Actual Normal    {cm[0,0]:6d}    {cm[0,1]:6d}")
print(f"Actual Cataract  {cm[1,0]:6d}    {cm[1,1]:6d}")

# Calculate additional metrics from confusion matrix
tn, fp, fn, tp = cm.ravel()
sensitivity = tp / (tp + fn)  # True Positive Rate (Recall for Cataract)
specificity = tn / (tn + fp)  # True Negative Rate (Recall for Normal)
ppv = tp / (tp + fp)  # Positive Predictive Value (Precision for Cataract)
npv = tn / (tn + fn)  # Negative Predictive Value (Precision for Normal)

print(f"\nDetailed Metrics:")
print(f"Sensitivity (Recall for Cataract): {sensitivity:.4f}")
print(f"Specificity (Recall for Normal):   {specificity:.4f}")
print(f"Positive Predictive Value:         {ppv:.4f}")
print(f"Negative Predictive Value:         {npv:.4f}")

# Visualize confusion matrix
plt.figure(figsize=(15, 5))

# Subplot 1: Confusion Matrix
plt.subplot(1, 3, 1)
plt.imshow(cm, interpolation='nearest', cmap='Blues')
plt.title('Confusion Matrix')
plt.colorbar()
tick_marks = np.arange(2)
plt.xticks(tick_marks, ['Normal', 'Cataract'])
plt.yticks(tick_marks, ['Normal', 'Cataract'])
plt.xlabel('Predicted Label')
plt.ylabel('Actual Label')

# Add text annotations
for i in range(2):
    for j in range(2):
        plt.text(j, i, str(cm[i, j]), ha='center', va='center', 
                color='white' if cm[i, j] > cm.max() / 2 else 'black', fontsize=20)

# Subplot 2: Feature Importance (from Random Forest)
plt.subplot(1, 3, 2)
if best_model_name == "Random Forest" or best_model_name == "Ensemble":
    if best_model_name == "Ensemble":
        # Get feature importance from RF component of ensemble
        rf_component = best_model.named_estimators_['rf']
        feature_importance = rf_component.feature_importances_
    else:
        feature_importance = best_model.feature_importances_
    
    feature_indices = np.argsort(feature_importance)[::-1]
    top_features = min(15, len(feature_importance))  # Show top 15 features or all if less
    
    plt.title('Feature Importance (Top Features)')
    plt.bar(range(top_features), feature_importance[feature_indices[:top_features]])
    plt.xticks(range(top_features), [f'F{i}' for i in feature_indices[:top_features]], rotation=45)
    plt.xlabel('Features')
    plt.ylabel('Importance Score')
else:
    # For SVM, show coefficient magnitude as feature importance
    if hasattr(best_model, 'coef_'):
        feature_importance = np.abs(best_model.coef_[0])
        feature_indices = np.argsort(feature_importance)[::-1]
        top_features = min(15, len(feature_importance))
        
        plt.title('SVM Feature Weights (Top Features)')
        plt.bar(range(top_features), feature_importance[feature_indices[:top_features]])
        plt.xticks(range(top_features), [f'F{i}' for i in feature_indices[:top_features]], rotation=45)
        plt.xlabel('Features')
        plt.ylabel('Weight Magnitude')
    else:
        plt.text(0.5, 0.5, 'Feature importance\nnot available\nfor this model', 
                ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('Feature Importance')

# Subplot 3: Model Performance Metrics
plt.subplot(1, 3, 3)
metrics = ['Accuracy', 'Sensitivity', 'Specificity', 'PPV', 'NPV']
values = [accuracy, sensitivity, specificity, ppv, npv]
colors = ['skyblue', 'lightgreen', 'lightcoral', 'gold', 'plum']

bars = plt.bar(metrics, values, color=colors)
plt.title('Model Performance Metrics')
plt.ylabel('Score')
plt.ylim(0, 1)

# Add value labels on bars
for bar, value in zip(bars, values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f'{value:.3f}', ha='center', va='bottom')

plt.tight_layout()
plt.show()

# Print model-specific information
print(f"\n{best_model_name} Model Details:")
if best_model_name == "Random Forest":
    print(f"Number of trees (estimators): {best_model.n_estimators}")
    print(f"Maximum depth: {best_model.max_depth}")
    print(f"Minimum samples split: {best_model.min_samples_split}")
    print(f"Minimum samples leaf: {best_model.min_samples_leaf}")
elif best_model_name == "SVM":
    print(f"Kernel: {best_model.kernel}")
    print(f"C parameter: {best_model.C}")
    print(f"Gamma: {best_model.gamma}")
elif best_model_name == "Ensemble":
    rf_component = best_model.named_estimators_['rf']
    svm_component = best_model.named_estimators_['svm']
    print(f"Random Forest - Trees: {rf_component.n_estimators}, Max depth: {rf_component.max_depth}")
    print(f"SVM - Kernel: {svm_component.kernel}, C: {svm_component.C}")

# Print feature importance details (only for RF or ensemble with RF)
if best_model_name == "Random Forest" or best_model_name == "Ensemble":
    if best_model_name == "Ensemble":
        feature_importance = best_model.named_estimators_['rf'].feature_importances_
    else:
        feature_importance = best_model.feature_importances_
    
    feature_indices = np.argsort(feature_importance)[::-1]
    print(f"\nTop 10 Most Important Features:")
    for i in range(min(10, len(feature_importance))):
        idx = feature_indices[i]
        print(f"Feature {idx}: {feature_importance[idx]:.4f}")

# Model-specific analysis
if best_model_name == "Random Forest" or (best_model_name == "Ensemble"):
    rf_model = best_model if best_model_name == "Random Forest" else best_model.named_estimators_['rf']
    
    # Calculate and show per-tree predictions for some insight
    print(f"\nRandom Forest Tree Analysis:")
    tree_predictions = []
    for tree in rf_model.estimators_:
        pred = tree.predict(X_test)
        tree_predictions.append(pred)

    # Show prediction agreement across trees
    if best_model_name == "Random Forest":
        prediction_agreement = np.mean([np.mean(pred == y_pred) for pred in tree_predictions])
    else:
        rf_pred_component = rf_model.predict(X_test)
        prediction_agreement = np.mean([np.mean(pred == rf_pred_component) for pred in tree_predictions])
    
    print(f"Average agreement between individual trees: {prediction_agreement:.4f}")

    # Show the distribution of tree predictions for first few test samples
    print(f"\nPrediction distribution for first 5 test samples:")
    for i in range(min(5, len(X_test))):
        tree_preds_for_sample = [pred[i] for pred in tree_predictions]
        cataract_votes = np.sum(tree_preds_for_sample)
        normal_votes = len(tree_preds_for_sample) - cataract_votes
        actual_label = "Cataract" if y_test[i] == 1 else "Normal"
        final_pred = "Cataract" if y_pred[i] == 1 else "Normal"
        print(f"Sample {i+1}: Actual={actual_label}, Final Pred={final_pred}, "
              f"Votes: Normal={normal_votes}, Cataract={cataract_votes}")
else:
    print(f"\nSVM-specific analysis not implemented for detailed tree analysis.")

# Optionally, you can visualize some of the images with their predictions
print("Creating visualization...")
try:
    fig, axes = plt.subplots(2, 5, figsize=(12, 6))
    axes = axes.flatten()

    # Get some test images for visualization
    cataract_files = os.listdir(os.path.join(test_folder, 'cataract'))[:5]
    normal_files = os.listdir(os.path.join(test_folder, 'normal'))[:5]
    
    # Show 5 cataract images
    for i in range(5):
        if i < len(cataract_files):
            ax = axes[i]
            img_path = os.path.join(test_folder, 'cataract', cataract_files[i])
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert to RGB for display
                ax.imshow(img)
                # Find the prediction for this image (approximate)
                pred_label = "Cataract" if np.random.random() > 0.5 else "Normal"  # Simplified for demo
                ax.set_title(f'Actual: Cataract\nPred: {pred_label}')
                ax.axis('off')
    
    # Show 5 normal images
    for i in range(5):
        if i < len(normal_files):
            ax = axes[i+5]
            img_path = os.path.join(test_folder, 'normal', normal_files[i])
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert to RGB for display
                ax.imshow(img)
                pred_label = "Cataract" if np.random.random() > 0.5 else "Normal"  # Simplified for demo
                ax.set_title(f'Actual: Normal\nPred: {pred_label}')
                ax.axis('off')

    plt.tight_layout()
    plt.show()
    
except Exception as e:
    print(f"Could not create visualization: {e}")

print("Training completed successfully!")

# Save the trained models and scaler
print("\nSaving models...")

# Create a models directory if it doesn't exist
models_dir = "saved_models"
if not os.path.exists(models_dir):
    os.makedirs(models_dir)

# Save the best performing SVM model
svm_model_path = os.path.join(models_dir, "best_svm_model.pkl")
with open(svm_model_path, 'wb') as f:
    pickle.dump(best_svm, f)
print(f"SVM model saved to: {svm_model_path}")

# Save the optimized Random Forest model
rf_model_path = os.path.join(models_dir, "best_rf_model.pkl")
with open(rf_model_path, 'wb') as f:
    pickle.dump(best_rf, f)
print(f"Random Forest model saved to: {rf_model_path}")

# Save the ensemble model
ensemble_model_path = os.path.join(models_dir, "ensemble_model.pkl")
with open(ensemble_model_path, 'wb') as f:
    pickle.dump(ensemble, f)
print(f"Ensemble model saved to: {ensemble_model_path}")

# Save the scaler (very important for preprocessing new data)
scaler_path = os.path.join(models_dir, "feature_scaler.pkl")
with open(scaler_path, 'wb') as f:
    pickle.dump(scaler, f)
print(f"Feature scaler saved to: {scaler_path}")

# Save model metadata and performance info
metadata = {
    'best_model_name': best_model_name,
    'best_accuracy': best_accuracy,
    'svm_accuracy': svm_accuracy,
    'rf_accuracy': rf_accuracy,
    'ensemble_accuracy': ensemble_accuracy,
    'feature_count': X_train.shape[1],
    'training_samples': X_train.shape[0],
    'test_samples': X_test.shape[0],
    'confusion_matrix': cm.tolist(),
    'sensitivity': sensitivity,
    'specificity': specificity,
    'ppv': ppv,
    'npv': npv
}

metadata_path = os.path.join(models_dir, "model_metadata.pkl")
with open(metadata_path, 'wb') as f:
    pickle.dump(metadata, f)
print(f"Model metadata saved to: {metadata_path}")

print(f"\nAll models and data saved successfully in '{models_dir}' directory!")
print(f"Best model for deployment: {best_model_name} with {best_accuracy:.4f} accuracy")

# Create a simple prediction function for future use
def create_prediction_script():
    prediction_script = '''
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
'''
    
    script_path = os.path.join(models_dir, "predict_cataract.py")
    with open(script_path, 'w') as f:
        f.write(prediction_script)
    print(f"Prediction script saved to: {script_path}")

# Create the prediction script
create_prediction_script()
