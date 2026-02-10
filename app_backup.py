from flask import Flask, render_template, request, redirect, url_for, jsonify, flash
import csv
import os
import logging
from datetime import datetime
import re

# Optional model loading
import pickle
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Import advanced modules
try:
    from scripts.advanced_preprocessing import text_processor, AdvancedTextProcessor
    from scripts.ml_models import ml_manager, MLModelManager
    ADVANCED_MODULES_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Advanced modules not available: {e}")
    ADVANCED_MODULES_AVAILABLE = False

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['SECRET_KEY'] = 'fake-job-detection-secure-key-2025'

# Try to load model and vectorizer if present
model = None
vectorizer = None
MODEL_PATH = os.path.join('models', 'model.pkl')
VECT_PATH = os.path.join('models', 'vectorizer.pkl')

def load_ml_models():
    """Load machine learning models with error handling."""
    global model, vectorizer
    try:
        if os.path.exists(MODEL_PATH):
            with open(MODEL_PATH, 'rb') as f:
                model = pickle.load(f)
                logger.info("Model loaded successfully")
        else:
            logger.warning(f"Model file not found at {MODEL_PATH}")
            
        if os.path.exists(VECT_PATH):
            with open(VECT_PATH, 'rb') as f:
                vectorizer = pickle.load(f)
                logger.info("Vectorizer loaded successfully")
        else:
            logger.warning(f"Vectorizer file not found at {VECT_PATH}")
            
        if model is not None and vectorizer is not None:
            logger.info("ML models loaded successfully - prediction available")
        else:
            logger.warning("Some ML models missing - prediction will show demo mode")
            
    except Exception as e:
        logger.error(f"Error loading ML models: {e}")
        model = None
        vectorizer = None

# Load models on startup
load_ml_models()

# File paths
USERS_CSV = os.path.join('static', 'database', 'users.csv')
PREDICTIONS_CSV = os.path.join('static', 'database', 'predictions.csv')

def ensure_database_dir():
    """Ensure database directory exists."""
    db_dir = os.path.dirname(USERS_CSV)
    if not os.path.exists(db_dir):
        os.makedirs(db_dir)

def save_user_if_new(username: str, password: str):
    """Save username/password with timestamp if not already present."""
    username = username.strip()
    password = password.strip()
    if not username:
        return False, "Username cannot be empty"

    ensure_database_dir()

    # ensure CSV exists
    if not os.path.exists(USERS_CSV):
        with open(USERS_CSV, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['username', 'password', 'saved_at'])

    # check duplicates
    with open(USERS_CSV, 'r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get('username') == username and row.get('password') == password:
                return False, "Credentials already saved"

    # append
    with open(USERS_CSV, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([username, password, datetime.utcnow().isoformat()])

    return True, "Credentials saved successfully"

def save_prediction(job_text: str, prediction: str, confidence: float = None):
    """Save prediction to database for analytics."""
    ensure_database_dir()
    
    if not os.path.exists(PREDICTIONS_CSV):
        with open(PREDICTIONS_CSV, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['timestamp', 'job_text_preview', 'prediction', 'confidence', 'text_length'])

    # Save preview of text (first 100 chars)
    text_preview = job_text[:100] + "..." if len(job_text) > 100 else job_text
    
    with open(PREDICTIONS_CSV, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            datetime.utcnow().isoformat(),
            text_preview,
            prediction,
            confidence,
            len(job_text)
        ])

def analyze_job_text(text: str) -> dict:
    """Analyze job text for suspicious patterns."""
    analysis = {
        'suspicious_words': [],
        'red_flags': [],
        'text_length': len(text),
        'word_count': len(text.split())
    }
    
    # Common suspicious words/phrases
    suspicious_patterns = [
        r'\b(work from home|remote|flexible|no experience|entry level|immediate start|quick money|easy money)\b',
        r'\b(commission|bonus|unlimited earning|get rich quick)\b',
        r'\b(paypal|bitcoin|cryptocurrency|crypto)\b',
        r'\b(mlm|multi level marketing|pyramid)\b'
    ]
    
    # Red flag indicators
    red_flags = [
        'no phone calls',
        'email only',
        'wire transfer',
        'send money',
        'upfront payment',
        'registration fee'
    ]
    
    text_lower = text.lower()
    
    for pattern in suspicious_patterns:
        matches = re.findall(pattern, text_lower, re.IGNORECASE)
        if matches:
            analysis['suspicious_words'].extend(matches)
    
    for flag in red_flags:
        if flag in text_lower:
            analysis['red_flags'].append(flag)
    
    return analysis

@app.route('/', methods=['GET'])
def home():
    """Homepage with optional login messages and system status."""
    login_msg = request.args.get('login_msg', '')
    system_status = {
        'model_loaded': model is not None,
        'vectorizer_loaded': vectorizer is not None,
        'prediction_available': model is not None and vectorizer is not None
    }
    return render_template('index.html', login_msg=login_msg, system_status=system_status)

@app.route('/login', methods=['POST'])
def login():
    """Handle user login/registration."""
    username = request.form.get('username', '').strip()
    password = request.form.get('password', '').strip()
    
    if not username or not password:
        return redirect(url_for('home', login_msg='Please enter both username and password.'))

    success, message = save_user_if_new(username, password)
    if success:
        return redirect(url_for('home', login_msg='Credentials saved successfully ✅'))
    else:
        return redirect(url_for('home', login_msg=message))

@app.route('/predict', methods=['POST'])
def predict():
    """Predict if job posting is fake or legitimate with advanced analysis."""
    # Collect all form data
    job_data = {
        'title': request.form.get('title', '').strip(),
        'department': request.form.get('department', '').strip(),
        'salary_range': request.form.get('salary_range', '').strip(),
        'company_profile': request.form.get('company_profile', '').strip(),
        'description': request.form.get('description', '').strip(),
        'requirements': request.form.get('requirements', '').strip(),
        'benefits': request.form.get('benefits', '').strip(),
        'telecommuting': request.form.get('telecommuting', '').strip(),
        'has_company_logo': request.form.get('has_company_logo', '').strip(),
        'has_questions': request.form.get('has_questions', '').strip(),
        'employment_type': request.form.get('employment_type', '').strip(),
        'required_experience': request.form.get('required_experience', '').strip(),
        'required_education': request.form.get('required_education', '').strip(),
        'industry': request.form.get('industry', '').strip(),
        'function': request.form.get('function', '').strip()
    }
    
    # Also check for direct text input
    direct_text = request.form.get('text', '').strip()
    if direct_text:
        job_data['description'] = direct_text
    
    # Combine all text fields for analysis
    text_fields = ['title', 'department', 'salary_range', 'company_profile', 
                   'description', 'requirements', 'benefits', 'employment_type',
                   'required_experience', 'required_education', 'industry', 'function']
    
    combined_text = ' '.join([job_data.get(field, '') for field in text_fields if job_data.get(field)])
    
    if not combined_text:
        return render_template('results.html', 
                             result='No input received.', 
                             analysis=None,
                             model_status='No text provided')

    # Perform advanced text analysis if available
    if ADVANCED_MODULES_AVAILABLE:
        try:
            # Advanced preprocessing and sentiment analysis
            advanced_analysis = text_processor.analyze_multiple_fields(job_data)
            
            # Use advanced ML models if available
            if ml_manager.trained_models:
                ml_prediction = ml_manager.predict_with_best_model(combined_text)
                result = ml_prediction['result']
                confidence = ml_prediction['confidence'] * 100
                model_used = ml_prediction['model_used']
                
                # Combine with sentiment analysis
                sentiment_analysis = {
                    'textblob_sentiment': advanced_analysis['overall']['textblob_sentiment'],
                    'vader_sentiment': advanced_analysis['overall']['vader_sentiment'],
                    'sentiment_category': advanced_analysis['overall']['sentiment_category'],
                    'is_suspicious_sentiment': advanced_analysis['overall']['is_suspicious'],
                    'named_entities': advanced_analysis['overall']['named_entities'][:10]  # Top 10 entities
                }
                
                # Enhanced analysis combining ML and NLP
                enhanced_analysis = {
                    'basic_analysis': analyze_job_text(combined_text),
                    'sentiment_analysis': sentiment_analysis,
                    'field_analysis': {k: v for k, v in advanced_analysis.items() if k != 'overall'},
                    'ml_prediction': ml_prediction
                }
                
                save_prediction(combined_text, result, confidence)
                
                return render_template('results.html', 
                                     result=result, 
                                     analysis=enhanced_analysis,
                                     confidence=confidence,
                                     model_status=f'Advanced ML ({model_used}) + NLP Analysis')
                
        except Exception as e:
            logger.error(f"Advanced analysis error: {e}")
            # Fall back to basic analysis
    
    # Fallback: Basic analysis (original functionality)
    analysis = analyze_job_text(combined_text)
    
    # If model and vectorizer present, transform and predict
    if model is None or vectorizer is None:
        # Fallback: analyze based on patterns
        fake_score = 0
        if analysis['red_flags']:
            fake_score += len(analysis['red_flags']) * 30
        if analysis['suspicious_words']:
            fake_score += len(analysis['suspicious_words']) * 15
        
        # Simple heuristic based on text length and patterns
        if analysis['text_length'] < 50:
            fake_score += 20
        if analysis['word_count'] < 10:
            fake_score += 25
            
        prediction = "🔴 Likely Fake Job Post" if fake_score > 50 else "🟡 Suspicious - Review Carefully"
        confidence = min(fake_score, 100)
        
        save_prediction(combined_text, prediction, confidence)
        
        return render_template('results.html', 
                             result=prediction, 
                             analysis=analysis,
                             confidence=confidence,
                             model_status='Demo Mode - ML models not loaded')

    try:
        # Use basic ML model for prediction
        text_vec = vectorizer.transform([combined_text])
    prediction = model.predict(text_vec)[0]
        prediction_proba = model.predict_proba(text_vec)[0]
        confidence = max(prediction_proba) * 100
        
        result = "🔴 Fake Job Post" if int(prediction) == 1 else "🟢 Legit Job Post"
        
        # Save prediction to database
        save_prediction(combined_text, result, confidence)
        
        return render_template('results.html', 
                             result=result, 
                             analysis=analysis,
                             confidence=confidence,
                             model_status='Basic ML Model Prediction')
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return render_template('results.html', 
                             result="Prediction failed due to error.", 
                             analysis=analysis,
                             model_status='Error in prediction')

@app.route('/api/analyze', methods=['POST'])
def api_analyze():
    """API endpoint for real-time text analysis."""
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error': 'No text provided'}), 400
    
    text = data['text'].strip()
    if not text:
        return jsonify({'error': 'Empty text'}), 400
    
    analysis = analyze_job_text(text)
    
    # Simple scoring based on patterns
    score = 0
    if analysis['red_flags']:
        score += len(analysis['red_flags']) * 30
    if analysis['suspicious_words']:
        score += len(analysis['suspicious_words']) * 15
    
    risk_level = "low"
    if score > 50:
        risk_level = "high"
    elif score > 25:
        risk_level = "medium"
    
    return jsonify({
        'risk_level': risk_level,
        'risk_score': min(score, 100),
        'analysis': analysis
    })

@app.route('/admin/stats')
def admin_stats():
    """Admin endpoint to view system statistics."""
    stats = {
        'model_status': 'loaded' if model is not None else 'not loaded',
        'vectorizer_status': 'loaded' if vectorizer is not None else 'not loaded',
        'predictions_count': 0,
        'users_count': 0
    }
    
    try:
        if os.path.exists(PREDICTIONS_CSV):
            with open(PREDICTIONS_CSV, 'r') as f:
                stats['predictions_count'] = sum(1 for line in f) - 1  # Subtract header
        
        if os.path.exists(USERS_CSV):
            with open(USERS_CSV, 'r') as f:
                stats['users_count'] = sum(1 for line in f) - 1  # Subtract header
    except Exception as e:
        logger.error(f"Error reading stats: {e}")
    
    return jsonify(stats)

@app.route('/api/sentiment', methods=['POST'])
def api_sentiment():
    """API endpoint for sentiment analysis."""
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error': 'No text provided'}), 400
    
    text = data['text'].strip()
    if not text:
        return jsonify({'error': 'Empty text'}), 400
    
    if ADVANCED_MODULES_AVAILABLE:
        try:
            analysis = text_processor.process_job_text(text)
            return jsonify({
                'textblob_sentiment': analysis['textblob_sentiment'],
                'vader_sentiment': analysis['vader_sentiment'],
                'sentiment_category': analysis['sentiment_category'],
                'is_suspicious': analysis['is_suspicious'],
                'named_entities': analysis['named_entities'][:5]  # Top 5 entities
            })
        except Exception as e:
            logger.error(f"Sentiment analysis error: {e}")
    
    # Fallback to basic analysis
    analysis = analyze_job_text(text)
    return jsonify({
        'textblob_sentiment': 0,
        'vader_sentiment': 0,
        'sentiment_category': 'Neutral',
        'is_suspicious': len(analysis['red_flags']) > 0,
        'named_entities': []
    })

@app.route('/api/train', methods=['POST'])
def api_train():
    """API endpoint to train models with provided data."""
    if not ADVANCED_MODULES_AVAILABLE:
        return jsonify({'error': 'Advanced modules not available'}), 400
    
    try:
        # Load data from CSV file if exists
        data_path = os.path.join('data', 'cleaned_dataset.csv')
        if not os.path.exists(data_path):
            return jsonify({'error': 'Training data not found'}), 400
        
        df = pd.read_csv(data_path)
        
        # Prepare data
        if 'fraudulent' not in df.columns:
            return jsonify({'error': 'Target column not found'}), 400
        
        # Combine text fields
        text_fields = ['title', 'description', 'company_profile', 'requirements', 'benefits']
        df['combined_text'] = df[text_fields].fillna('').apply(lambda x: ' '.join(x), axis=1)
        
        # Prepare features
        X = ml_manager.prepare_features(df['combined_text'], fit_vectorizer=True)
        y = df['fraudulent']
        
        # Train models
        results = ml_manager.train_models(X, y)
        
        # Save models
        ml_manager.save_models()
        
        return jsonify({
            'status': 'success',
            'models_trained': list(results.keys()),
            'performance': {name: {'accuracy': res.get('accuracy', 0)} for name, res in results.items()}
        })
        
    except Exception as e:
        logger.error(f"Training error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/features', methods=['GET'])
def api_features():
    """API endpoint to get feature importance."""
    if not ADVANCED_MODULES_AVAILABLE or not ml_manager.trained_models:
        return jsonify({'error': 'No trained models available'}), 400
    
    try:
        model_name = request.args.get('model', 'Random Forest')
        top_n = int(request.args.get('top_n', 20))
        
        features = ml_manager.get_feature_importance(model_name, top_n)
        
        if features:
            return jsonify({
                'model': model_name,
                'features': [{'name': name, 'importance': importance} for name, importance in features]
            })
        else:
            return jsonify({'error': 'Feature importance not available for this model'}), 400
            
    except Exception as e:
        logger.error(f"Feature importance error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'vectorizer_loaded': vectorizer is not None,
        'advanced_modules_available': ADVANCED_MODULES_AVAILABLE,
        'ml_models_trained': len(ml_manager.trained_models) if ADVANCED_MODULES_AVAILABLE else 0,
        'timestamp': datetime.utcnow().isoformat()
    })

if __name__ == '__main__':
    # debug True for development; set to False in production
    app.run(host='127.0.0.1', port=5000, debug=True)
