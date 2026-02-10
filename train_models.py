"""
Training script for the Fake Job Detection models
This script integrates the advanced ML functionality from the Jupyter notebook
"""
import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Add the project root to the path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

try:
    from scripts.advanced_preprocessing import AdvancedTextProcessor
    from scripts.ml_models import MLModelManager
    print("✅ Advanced modules imported successfully")
except ImportError as e:
    print(f"❌ Error importing advanced modules: {e}")
    sys.exit(1)

def main():
    print("🚀 Starting Fake Job Detection Model Training")
    print("=" * 50)
    
    # Check if data file exists
    data_path = project_root / 'data' / 'cleaned_dataset.csv'
    if not data_path.exists():
        print(f"❌ Data file not found at: {data_path}")
        print("Please ensure you have the cleaned dataset in the data/ folder")
        return
    
    # Load data
    print("📊 Loading dataset...")
    try:
        df = pd.read_csv(data_path)
        print(f"✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return
    
    # Check required columns
    required_columns = ['fraudulent']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        print(f"❌ Missing required columns: {missing_columns}")
        return
    
    # Initialize processors
    print("🔧 Initializing text processor...")
    text_processor = AdvancedTextProcessor()
    
    print("🤖 Initializing ML model manager...")
    ml_manager = MLModelManager()
    
    # Prepare data
    print("📝 Preparing text data...")
    text_fields = ['title', 'description', 'company_profile', 'requirements', 'benefits']
    
    # Check which text fields exist in the dataset
    available_fields = [field for field in text_fields if field in df.columns]
    print(f"📋 Available text fields: {available_fields}")
    
    # Combine text fields
    df['combined_text'] = df[available_fields].fillna('').apply(
        lambda x: ' '.join(str(val) for val in x if val), axis=1
    )
    
    # Remove rows with empty text
    df = df[df['combined_text'].str.strip() != '']
    print(f"📊 Dataset after text processing: {df.shape[0]} rows")
    
    # Prepare features
    print("🔢 Preparing TF-IDF features...")
    X = ml_manager.prepare_features(df['combined_text'], fit_vectorizer=True)
    y = df['fraudulent']
    
    print(f"✅ Features prepared: {X.shape[1]} features")
    print(f"📊 Target distribution: {y.value_counts().to_dict()}")
    
    # Train models
    print("\n🤖 Training multiple ML models...")
    print("-" * 30)
    
    results = ml_manager.train_models(X, y, test_size=0.2)
    
    # Display results
    print("\n📈 Training Results:")
    print("=" * 30)
    
    best_model = None
    best_accuracy = 0
    
    for name, result in results.items():
        if 'error' in result:
            print(f"❌ {name}: {result['error']}")
        else:
            accuracy = result['accuracy']
            roc_auc = result.get('roc_auc', 'N/A')
            print(f"✅ {name}: Accuracy = {accuracy:.4f}, ROC-AUC = {roc_auc}")
            
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_model = name
    
    print(f"\n🏆 Best Model: {best_model} (Accuracy: {best_accuracy:.4f})")
    
    # Save models
    print("\n💾 Saving trained models...")
    models_path = project_root / 'models'
    models_path.mkdir(exist_ok=True)
    
    ml_manager.save_models(str(models_path) + '/')
    
    # Save feature importance if available
    if best_model:
        print(f"📊 Getting feature importance for {best_model}...")
        features = ml_manager.get_feature_importance(best_model, top_n=20)
        
        if features:
            importance_df = pd.DataFrame(features, columns=['feature', 'importance'])
            importance_path = models_path / 'feature_importance.csv'
            importance_df.to_csv(importance_path, index=False)
            print(f"✅ Feature importance saved to: {importance_path}")
            
            print("\n🔝 Top 10 Important Features:")
            for i, (feature, importance) in enumerate(features[:10], 1):
                print(f"{i:2d}. {feature:<30} {importance:.4f}")
    
    print("\n🎉 Training completed successfully!")
    print("=" * 50)
    print("Your models are now ready to use in the Flask application!")

if __name__ == "__main__":
    main()
