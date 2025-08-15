#!/usr/bin/env python3
"""
Test script to demonstrate loading and using the saved cataract detection models
"""

import os
import sys
import pickle
import numpy as np

# Add the saved models directory to the path
sys.path.append('saved_models')

def load_model_info():
    """Load and display model information"""
    try:
        # Load metadata
        with open('saved_models/model_metadata.pkl', 'rb') as f:
            metadata = pickle.load(f)
        
        print("="*60)
        print("SAVED CATARACT DETECTION MODELS INFORMATION")
        print("="*60)
        
        print(f"Best Model: {metadata['best_model_name']}")
        print(f"Best Accuracy: {metadata['best_accuracy']:.4f}")
        print(f"Feature Count: {metadata['feature_count']}")
        print(f"Training Samples: {metadata['training_samples']}")
        print(f"Test Samples: {metadata['test_samples']}")
        
        print(f"\nModel Performance Comparison:")
        print(f"- SVM Accuracy: {metadata['svm_accuracy']:.4f}")
        print(f"- Random Forest Accuracy: {metadata['rf_accuracy']:.4f}")
        print(f"- Ensemble Accuracy: {metadata['ensemble_accuracy']:.4f}")
        
        print(f"\nDetailed Metrics:")
        print(f"- Sensitivity: {metadata['sensitivity']:.4f}")
        print(f"- Specificity: {metadata['specificity']:.4f}")
        print(f"- Positive Predictive Value: {metadata['ppv']:.4f}")
        print(f"- Negative Predictive Value: {metadata['npv']:.4f}")
        
        print(f"\nConfusion Matrix:")
        cm = metadata['confusion_matrix']
        print("                 Predicted")
        print("                Normal  Cataract")
        print(f"Actual Normal    {cm[0][0]:6d}    {cm[0][1]:6d}")
        print(f"Actual Cataract  {cm[1][0]:6d}    {cm[1][1]:6d}")
        
        return metadata
        
    except Exception as e:
        print(f"Error loading model metadata: {e}")
        return None

def test_model_loading():
    """Test loading individual models"""
    try:
        print("\n" + "="*60)
        print("TESTING MODEL LOADING")
        print("="*60)
        
        # Load SVM model
        with open('saved_models/best_svm_model.pkl', 'rb') as f:
            svm_model = pickle.load(f)
        print("✓ SVM model loaded successfully")
        print(f"  - Kernel: {svm_model.kernel}")
        print(f"  - C parameter: {svm_model.C}")
        print(f"  - Gamma: {svm_model.gamma}")
        
        # Load Random Forest model
        with open('saved_models/best_rf_model.pkl', 'rb') as f:
            rf_model = pickle.load(f)
        print("✓ Random Forest model loaded successfully")
        print(f"  - Number of estimators: {rf_model.n_estimators}")
        print(f"  - Max depth: {rf_model.max_depth}")
        print(f"  - Min samples split: {rf_model.min_samples_split}")
        
        # Load Ensemble model
        with open('saved_models/ensemble_model.pkl', 'rb') as f:
            ensemble_model = pickle.load(f)
        print("✓ Ensemble model loaded successfully")
        print(f"  - Voting type: {ensemble_model.voting}")
        print(f"  - Number of estimators: {len(ensemble_model.estimators)}")
        
        # Load scaler
        with open('saved_models/feature_scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        print("✓ Feature scaler loaded successfully")
        print(f"  - Feature mean shape: {scaler.mean_.shape}")
        print(f"  - Feature scale shape: {scaler.scale_.shape}")
        
        return True
        
    except Exception as e:
        print(f"✗ Error loading models: {e}")
        return False

def demonstrate_prediction():
    """Demonstrate how to use the prediction script"""
    print("\n" + "="*60)
    print("PREDICTION SCRIPT USAGE EXAMPLE")
    print("="*60)
    
    print("The saved prediction script 'saved_models/predict_cataract.py' can be used as follows:")
    print()
    print("```python")
    print("from saved_models.predict_cataract import predict_cataract")
    print()
    print("# Predict using SVM (best model)")
    print("result, confidence = predict_cataract('path/to/eye_image.png', model_type='svm')")
    print("print(f'Prediction: {result}, Confidence: {confidence:.4f}')")
    print()
    print("# Predict using Random Forest")
    print("result, confidence = predict_cataract('path/to/eye_image.png', model_type='rf')")
    print()
    print("# Predict using Ensemble")
    print("result, confidence = predict_cataract('path/to/eye_image.png', model_type='ensemble')")
    print("```")
    print()
    print("Note: The prediction script includes all necessary feature extraction functions")
    print("and will automatically load the saved models and scaler.")

if __name__ == "__main__":
    # Load and display model information
    metadata = load_model_info()
    
    if metadata:
        # Test model loading
        if test_model_loading():
            print("\n✓ All models loaded successfully!")
        
        # Show prediction usage
        demonstrate_prediction()
        
        print("\n" + "="*60)
        print("SUMMARY")
        print("="*60)
        print("Your cataract detection models have been saved successfully!")
        print(f"Best model: {metadata['best_model_name']} with {metadata['best_accuracy']:.2%} accuracy")
        print("\nSaved files:")
        print("- saved_models/best_svm_model.pkl (Best performing model)")
        print("- saved_models/best_rf_model.pkl (Random Forest model)")
        print("- saved_models/ensemble_model.pkl (Ensemble model)")
        print("- saved_models/feature_scaler.pkl (Essential for preprocessing)")
        print("- saved_models/model_metadata.pkl (Performance metrics)")
        print("- saved_models/predict_cataract.py (Ready-to-use prediction script)")
        
    else:
        print("Failed to load model information.")
