"""
Advanced ML models integrated from the Jupyter notebook
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score, roc_curve
import warnings
warnings.filterwarnings('ignore')

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("Warning: XGBoost not available. Install with: pip install xgboost")

class MLModelManager:
    def __init__(self):
        self.models = {}
        self.vectorizer = None
        self.trained_models = {}
        self.model_performance = {}
        
        # Initialize models
        self._initialize_models()

    def _initialize_models(self):
        """Initialize all available models"""
        self.models = {
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "SVM": SVC(kernel='linear', probability=True, random_state=42),
            "Logistic Regression": LogisticRegression(max_iter=500, random_state=42),
            "KNN": KNeighborsClassifier(n_neighbors=5),
            "Naive Bayes": MultinomialNB(),
            "MLPClassifier": MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, random_state=42)
        }
        
        if XGBOOST_AVAILABLE:
            self.models["XGBoost"] = xgb.XGBClassifier(
                use_label_encoder=False, 
                eval_metric='logloss', 
                random_state=42
            )

    def prepare_features(self, texts, fit_vectorizer=True):
        """Prepare TF-IDF features from texts"""
        if fit_vectorizer or self.vectorizer is None:
            self.vectorizer = TfidfVectorizer(
                stop_words='english', 
                max_features=5000,
                ngram_range=(1, 2)  # Include bigrams
            )
            X = self.vectorizer.fit_transform(texts)
        else:
            X = self.vectorizer.transform(texts)
        
        return X

    def train_models(self, X, y, test_size=0.2):
        """Train all models and evaluate performance"""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=42
        )
        
        results = {}
        
        for name, model in self.models.items():
            try:
                # Train model
                if name == "XGBoost" and XGBOOST_AVAILABLE:
                    model.fit(
                        X_train, y_train,
                        eval_set=[(X_train, y_train), (X_test, y_test)],
                        verbose=False
                    )
                else:
                    model.fit(X_train, y_train)
                
                # Predictions
                y_pred = model.predict(X_test)
                y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
                
                # Metrics
                accuracy = accuracy_score(y_test, y_pred)
                cm = confusion_matrix(y_test, y_pred)
                report = classification_report(y_test, y_pred, output_dict=True)
                
                roc_auc = None
                fpr, tpr = None, None
                if y_proba is not None:
                    roc_auc = roc_auc_score(y_test, y_proba)
                    fpr, tpr, _ = roc_curve(y_test, y_proba)
                
                results[name] = {
                    "accuracy": accuracy,
                    "confusion_matrix": cm,
                    "classification_report": report,
                    "roc_auc": roc_auc,
                    "fpr": fpr,
                    "tpr": tpr,
                    "model": model
                }
                
                # Store trained model
                self.trained_models[name] = model
                
                print(f"{name}: Accuracy = {accuracy:.4f}, ROC-AUC = {roc_auc:.4f if roc_auc else 'N/A'}")
                
            except Exception as e:
                print(f"Error training {name}: {e}")
                results[name] = {"error": str(e)}
        
        self.model_performance = results
        return results

    def predict_with_best_model(self, text, model_name=None):
        """Make prediction using the best model or specified model"""
        if model_name and model_name in self.trained_models:
            model = self.trained_models[model_name]
        elif self.trained_models:
            # Use model with highest accuracy
            best_model_name = max(
                self.model_performance.keys(),
                key=lambda x: self.model_performance[x].get('accuracy', 0)
            )
            model = self.trained_models[best_model_name]
            model_name = best_model_name
        else:
            raise ValueError("No trained models available")
        
        # Prepare features
        X = self.prepare_features([text], fit_vectorizer=False)
        
        # Predict
        prediction = model.predict(X)[0]
        probability = model.predict_proba(X)[0] if hasattr(model, "predict_proba") else None
        
        confidence = max(probability) if probability is not None else 0
        
        return {
            "prediction": int(prediction),
            "confidence": float(confidence),
            "probability": probability.tolist() if probability is not None else None,
            "model_used": model_name,
            "result": "🔴 Fake Job Post" if prediction == 1 else "🟢 Legit Job Post"
        }

    def get_feature_importance(self, model_name="Random Forest", top_n=20):
        """Get feature importance for interpretable models"""
        if model_name not in self.trained_models:
            return None
        
        model = self.trained_models[model_name]
        
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            indices = np.argsort(importances)[-top_n:][::-1]
            
            if self.vectorizer:
                feature_names = self.vectorizer.get_feature_names_out()
                return [(feature_names[i], importances[i]) for i in indices]
        
        return None

    def save_models(self, path_prefix="models/"):
        """Save trained models and vectorizer"""
        import pickle
        import os
        
        os.makedirs(path_prefix, exist_ok=True)
        
        # Save vectorizer
        if self.vectorizer:
            with open(f"{path_prefix}vectorizer.pkl", 'wb') as f:
                pickle.dump(self.vectorizer, f)
        
        # Save best model
        if self.trained_models:
            best_model_name = max(
                self.model_performance.keys(),
                key=lambda x: self.model_performance[x].get('accuracy', 0)
            )
            with open(f"{path_prefix}best_model.pkl", 'wb') as f:
                pickle.dump(self.trained_models[best_model_name], f)

    def load_models(self, path_prefix="models/"):
        """Load trained models and vectorizer"""
        import pickle
        import os
        
        # Load vectorizer
        vectorizer_path = f"{path_prefix}vectorizer.pkl"
        if os.path.exists(vectorizer_path):
            with open(vectorizer_path, 'rb') as f:
                self.vectorizer = pickle.load(f)
        
        # Load best model
        model_path = f"{path_prefix}best_model.pkl"
        if os.path.exists(model_path):
            with open(model_path, 'rb') as f:
                self.trained_models["Best Model"] = pickle.load(f)

# Initialize global model manager
ml_manager = MLModelManager()
