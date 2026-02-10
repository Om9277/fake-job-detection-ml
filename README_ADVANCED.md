# Fake Job Detection System - Advanced Integration

This is a comprehensive Flask web application that combines advanced NLP and machine learning techniques to detect fake job postings. The system integrates the functionality from your Jupyter notebook into a production-ready web application.

## 🚀 Features

### Advanced NLP Processing
- **Text Preprocessing**: Tokenization, stopword removal, lemmatization
- **Sentiment Analysis**: Both TextBlob and VADER sentiment analysis
- **Named Entity Recognition**: Using spaCy for entity extraction
- **Advanced Text Cleaning**: Comprehensive text normalization

### Multiple ML Models
- **Random Forest**: High accuracy and interpretability
- **XGBoost**: Gradient boosting for superior performance
- **SVM**: Support Vector Machine for robust classification
- **Logistic Regression**: Fast and reliable baseline
- **Naive Bayes**: Probabilistic classification
- **KNN**: K-Nearest Neighbors for pattern matching
- **MLPClassifier**: Neural network approach

### Real-time Analysis
- **Live Sentiment Analysis**: Real-time sentiment scoring as you type
- **Pattern Detection**: Automatic detection of suspicious patterns
- **Risk Assessment**: Multi-factor risk scoring
- **Detailed Reports**: Comprehensive analysis with confidence scores

### Web Interface
- **Modern UI**: Clean, responsive design with dark theme
- **Real-time Feedback**: Instant analysis and suggestions
- **Print Reports**: Generate printable analysis reports
- **Mobile Friendly**: Optimized for all devices

## 📁 Project Structure

```
FakeJobDetectionSystem/
├── app.py                          # Main Flask application
├── requirements.txt                 # Python dependencies
├── scripts/
│   ├── advanced_preprocessing.py    # NLP processing functions
│   ├── ml_models.py                # ML model management
│   └── train_models.py             # Model training script
├── templates/
│   ├── index.html                  # Main page
│   └── results.html                # Results page
├── static/
│   ├── css/style.css               # Styling
│   ├── js/main.js                  # JavaScript functionality
│   ├── images/                     # Images and logos
│   └── database/                   # CSV databases
├── models/                         # Trained ML models
├── data/                           # Training datasets
└── venv/                          # Virtual environment
```

## 🛠️ Installation & Setup

### 1. Clone and Setup Environment
```bash
cd FakeJobDetectionSystem
python -m venv venv
venv\Scripts\activate  # Windows
# or
source venv/bin/activate  # Linux/Mac
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Download spaCy Model
```bash
python -m spacy download en_core_web_sm
```

### 4. Prepare Training Data
Place your cleaned dataset as `data/cleaned_dataset.csv` with the following columns:
- `title`: Job title
- `description`: Job description
- `company_profile`: Company information
- `requirements`: Job requirements
- `benefits`: Job benefits
- `fraudulent`: Target variable (0=legit, 1=fake)

### 5. Train Models (Optional)
```bash
python scripts/train_models.py
```

### 6. Run the Application
```bash
python app.py
```

The application will be available at `http://127.0.0.1:5000`

## 🎯 Usage

### Basic Usage
1. Open the web application
2. Fill in the job posting details
3. Click "Check Job" to analyze
4. Review the comprehensive analysis results

### API Endpoints

#### Analyze Text
```bash
POST /api/analyze
{
  "text": "Your job posting text here"
}
```

#### Sentiment Analysis
```bash
POST /api/sentiment
{
  "text": "Text to analyze sentiment"
}
```

#### Train Models
```bash
POST /api/train
```

#### Get Feature Importance
```bash
GET /api/features?model=Random Forest&top_n=20
```

#### Health Check
```bash
GET /health
```

## 📊 Analysis Features

### Sentiment Analysis
- **TextBlob**: General sentiment polarity (-1 to 1)
- **VADER**: Social media optimized sentiment
- **Categorization**: Positive, Negative, Neutral
- **Suspicion Detection**: Overly positive sentiment flags

### Pattern Detection
- **Red Flags**: Suspicious phrases and terms
- **Named Entities**: Companies, locations, skills
- **Text Statistics**: Length, word count analysis
- **Field Analysis**: Individual field assessment

### ML Predictions
- **Confidence Scores**: Prediction reliability
- **Model Information**: Which model was used
- **Probability Scores**: Detailed probability breakdown
- **Feature Importance**: Key factors in decision

## 🔧 Configuration

### Environment Variables
- `FLASK_ENV`: Set to `development` or `production`
- `SECRET_KEY`: Flask secret key for sessions

### Model Configuration
Models can be configured in `scripts/ml_models.py`:
- Adjust hyperparameters
- Add new models
- Modify feature extraction

### UI Customization
- Colors and themes in `static/css/style.css`
- Layout modifications in templates
- JavaScript functionality in `static/js/main.js`

## 📈 Performance

### Model Performance
The system automatically compares multiple models:
- **Random Forest**: Typically 85-95% accuracy
- **XGBoost**: Often achieves highest accuracy
- **SVM**: Good for high-dimensional data
- **Ensemble**: Combines multiple models for robustness

### Optimization Features
- **TF-IDF Vectorization**: Efficient text representation
- **Batch Processing**: Handles large datasets
- **Caching**: Model and vectorizer persistence
- **Async Processing**: Non-blocking analysis

## 🚨 Troubleshooting

### Common Issues

1. **spaCy Model Not Found**
   ```bash
   python -m spacy download en_core_web_sm
   ```

2. **XGBoost Installation Issues**
   ```bash
   pip install xgboost
   ```

3. **NLTK Data Missing**
   The application automatically downloads required NLTK data.

4. **Memory Issues with Large Datasets**
   - Reduce `max_features` in TF-IDF vectorizer
   - Use batch processing for training

### Debug Mode
Enable debug mode in `app.py`:
```python
app.run(host='127.0.0.1', port=5000, debug=True)
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

- **NLTK**: Natural language processing
- **spaCy**: Advanced NLP
- **scikit-learn**: Machine learning algorithms
- **XGBoost**: Gradient boosting
- **Flask**: Web framework

## 📞 Support

For issues and questions:
1. Check the troubleshooting section
2. Review the logs in the terminal
3. Check the `/health` endpoint
4. Ensure all dependencies are installed

---

**Ready to detect fake job postings with advanced AI! 🎯**
