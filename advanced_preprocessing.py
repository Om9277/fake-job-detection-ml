"""
Advanced NLP preprocessing functions integrated from the Jupyter notebook
"""
import pandas as pd
import numpy as np
import nltk
import string
import re
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.sentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
import spacy
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)
    nltk.download('vader_lexicon', quiet=True)
except:
    pass

class AdvancedTextProcessor:
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        self.sia = SentimentIntensityAnalyzer()
        
        # Try to load spaCy model
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("Warning: spaCy model 'en_core_web_sm' not found. NER features will be disabled.")
            self.nlp = None

    def clean_text(self, text):
        """Clean and preprocess text"""
        if not isinstance(text, str) or not text.strip():
            return ""
        
        # Convert to lowercase and tokenize
        tokens = word_tokenize(text.lower())
        
        # Remove stopwords and punctuation
        tokens = [word for word in tokens if word not in self.stop_words and word not in string.punctuation]
        
        # Lemmatize
        tokens = [self.lemmatizer.lemmatize(word) for word in tokens]
        
        return " ".join(tokens)

    def clean_tokens(self, text):
        """Clean tokens and return as list"""
        if not isinstance(text, str) or not text.strip():
            return []
        
        tokens = word_tokenize(text)
        return [word.lower() for word in tokens if word.isalpha() and word.lower() not in self.stop_words]

    def lemmatize_tokens(self, tokens):
        """Lemmatize a list of tokens"""
        if not isinstance(tokens, list):
            return []
        return [self.lemmatizer.lemmatize(word) for word in tokens]

    def get_textblob_sentiment(self, text):
        """Get sentiment using TextBlob"""
        if not isinstance(text, str) or not text.strip():
            return 0
        try:
            return TextBlob(text).sentiment.polarity
        except:
            return 0

    def get_vader_sentiment(self, text):
        """Get sentiment using VADER"""
        if not isinstance(text, str) or not text.strip():
            return 0
        try:
            return self.sia.polarity_scores(text)["compound"]
        except:
            return 0

    def categorize_sentiment(self, score):
        """Categorize sentiment score"""
        if score > 0.2:
            return "Positive"
        elif score < -0.2:
            return "Negative"
        else:
            return "Neutral"

    def extract_named_entities(self, text):
        """Extract named entities using spaCy"""
        if not self.nlp or not isinstance(text, str) or not text.strip():
            return []
        
        try:
            doc = self.nlp(text)
            return [(ent.text, ent.label_) for ent in doc.ents]
        except:
            return []

    def process_job_text(self, text):
        """Comprehensive text processing for job descriptions"""
        if not isinstance(text, str) or not text.strip():
            return {
                'cleaned_text': '',
                'tokens': [],
                'lemmatized_tokens': [],
                'textblob_sentiment': 0,
                'vader_sentiment': 0,
                'sentiment_category': 'Neutral',
                'named_entities': [],
                'is_suspicious': False,
                'text_length': 0,
                'word_count': 0
            }
        
        # Basic cleaning
        cleaned_text = self.clean_text(text)
        tokens = self.clean_tokens(text)
        lemmatized_tokens = self.lemmatize_tokens(tokens)
        
        # Sentiment analysis
        textblob_sentiment = self.get_textblob_sentiment(text)
        vader_sentiment = self.get_vader_sentiment(text)
        sentiment_category = self.categorize_sentiment(vader_sentiment)
        
        # Named entity recognition
        named_entities = self.extract_named_entities(text)
        
        # Suspicion detection (overly positive sentiment might indicate fake job)
        is_suspicious = vader_sentiment > 0.8
        
        return {
            'cleaned_text': cleaned_text,
            'tokens': tokens,
            'lemmatized_tokens': lemmatized_tokens,
            'textblob_sentiment': textblob_sentiment,
            'vader_sentiment': vader_sentiment,
            'sentiment_category': sentiment_category,
            'named_entities': named_entities,
            'is_suspicious': is_suspicious,
            'text_length': len(text),
            'word_count': len(text.split())
        }

    def analyze_multiple_fields(self, job_data):
        """Analyze multiple job fields comprehensively"""
        analysis = {}
        
        # Process each text field
        text_fields = ['title', 'description', 'company_profile', 'requirements', 'benefits']
        
        for field in text_fields:
            if field in job_data and job_data[field]:
                analysis[field] = self.process_job_text(str(job_data[field]))
            else:
                analysis[field] = self.process_job_text('')
        
        # Overall analysis
        all_text = ' '.join([str(job_data.get(field, '')) for field in text_fields])
        analysis['overall'] = self.process_job_text(all_text)
        
        return analysis

def create_feature_vector(text, vectorizer=None):
    """Create TF-IDF feature vector"""
    if not vectorizer:
        from sklearn.feature_extraction.text import TfidfVectorizer
        vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
    
    if not isinstance(text, str) or not text.strip():
        text = ""
    
    return vectorizer.transform([text])

# Initialize global processor
text_processor = AdvancedTextProcessor()
