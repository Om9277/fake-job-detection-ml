from flask import Flask, render_template, request, redirect, url_for
import os, csv, logging, re
from datetime import datetime, date # Import date object too
import requests
from bs4 import BeautifulSoup

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['SECRET_KEY'] = 'fake-job-detection-secure-key-2025'

# Paths
USERS_CSV = os.path.join('static', 'database', 'users.csv')
PREDICTIONS_CSV = os.path.join('static', 'database', 'predictions.csv')

def ensure_database_dir():
    db_dir = os.path.dirname(USERS_CSV)
    if db_dir and not os.path.exists(db_dir):
        os.makedirs(db_dir, exist_ok=True)

# ----------------------------------------------------------------------
# USER AUTHENTICATION FUNCTIONS (CSV)
# ----------------------------------------------------------------------
def save_user_if_new(username: str, email: str, password: str):
    """Saves user data to the CSV file, including email."""
    username = username.strip()
    email = email.strip()
    password = password.strip()
    
    if not username or not email or not password:
        return False, "All fields (username, email, password) are required."

    ensure_database_dir()
    
    # 1. Check if the CSV exists and create it with the correct header if not
    if not os.path.exists(USERS_CSV):
        with open(USERS_CSV, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['username', 'email', 'password', 'saved_at'])

    # 2. Check for existing credentials (username or email)
    with open(USERS_CSV, 'r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get('username') == username:
                return False, "Username already taken."
            if row.get('email') == email:
                return False, "Email already registered."

    # 3. Save the new user data
    with open(USERS_CSV, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([username, email, password, datetime.utcnow().isoformat()])
    return True, "Registration successful! Please log in."
    
def save_prediction(text: str, prediction: str, confidence: float = None):
    ensure_database_dir()
    if not os.path.exists(PREDICTIONS_CSV):
        with open(PREDICTIONS_CSV, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['timestamp', 'preview', 'prediction', 'confidence', 'length'])
    preview = (text[:120] + '...') if len(text) > 120 else text
    with open(PREDICTIONS_CSV, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([datetime.utcnow().isoformat(), preview, prediction, confidence or '', len(text)])

# ----------------------------------------------------------------------
# ANALYSIS & SCRAPING FUNCTIONS
# ----------------------------------------------------------------------
def analyze_job_text(text: str):
    text_lower = (text or '').lower()
    analysis = {
        'suspicious_words': [],
        'red_flags': [],
        'text_length': len(text or ''),
        'word_count': len((text or '').split())
    }
    suspicious_patterns = [
        r'\b(no experience|required|immediate start|easy money|quick money|get rich)\b',
        r'\b(bitcoin|paypal|wire transfer|cryptocurrency|crypto)\b',
        r'\b(commission|bonus|unlimited earning)\b',
        r'\b(mlm|multi level marketing|pyramid)\b'
    ]
    red_flags = ['upfront payment', 'registration fee', 'send money', 'email only', 'no phone calls']
    for p in suspicious_patterns:
        matches = re.findall(p, text_lower, re.IGNORECASE)
        if matches:
            if isinstance(matches[0], tuple):
                for m in matches:
                    analysis['suspicious_words'].append(' '.join([s for s in m if s]))
            else:
                analysis['suspicious_words'].extend(matches)
    for flag in red_flags:
        if flag in text_lower:
            analysis['red_flags'].append(flag)
    return analysis

# FIX 2: Re-adding the missing scraping helper function
def extract_linkedin_job_text(soup: BeautifulSoup) -> str:
    """Attempts to find the job description text using known LinkedIn CSS selectors."""
    selectors = [
        'div.description__text--rich', 
        'div.job-details-jobs-unified-top-card__content--two-pane', 
        'section.show-more-less-html' 
    ]

    for selector in selectors:
        element = soup.select_one(selector)
        if element:
            text = element.get_text(separator=' ', strip=True)
            logger.info(f"Successfully extracted text using selector: {selector}")
            return text

    logger.warning("LinkedIn-specific selectors failed. Falling back to generic extraction.")
    main_content = soup.find('main') or soup.find('body')
    if main_content:
        return main_content.get_text(separator=' ', strip=True)
    
    return ""

# ----------------------------------------------------------------------
# FLASK ROUTES
# ----------------------------------------------------------------------

# FIX 1: Passing the current year to the template
@app.route('/', methods=['GET'])
def home():
    """Initial landing page with navigation (index.html)"""
    current_year = datetime.now().year
    return render_template('index.html', current_year=current_year)

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    """Handles user registration and redirects to login on success (signup.html)"""
    current_year = datetime.now().year
    if request.method == 'GET':
        return render_template('signup.html', login_msg=request.args.get('login_msg',''), current_year=current_year)
        
    username = request.form.get('username','').strip()
    email = request.form.get('email','').strip() 
    password = request.form.get('password','').strip()
    
    success, message = save_user_if_new(username, email, password)
    
    if success:
        return redirect(url_for('log_in', login_msg=message))
        
    return redirect(url_for('signup', login_msg=message))

@app.route('/login', methods=['GET', 'POST'])
def log_in():
    """Handles user login using CSV file."""
    current_year = datetime.now().year
    if request.method == 'GET':
        return render_template('login.html', login_msg=request.args.get('login_msg',''), current_year=current_year)
        
    username_or_email = request.form.get('username_or_email', '').strip()
    password = request.form.get('password', '').strip()
    
    if not username_or_email or not password:
        return redirect(url_for('log_in', login_msg='Please enter username/email and password.'))
        
    try:
        with open(USERS_CSV, 'r', newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Success: Check if username OR email matches AND password matches (Plain Text)
                user_matches = row.get('username') == username_or_email
                email_matches = row.get('email') == username_or_email
                password_matches = row.get('password') == password # Plain text check
                
                if (user_matches or email_matches) and password_matches:
                    logged_in_user = row.get('username') or 'User' 
                    return redirect(url_for('predict_page', login_msg=f"Welcome, {logged_in_user}! Please provide a URL for analysis."))

    except FileNotFoundError:
        return redirect(url_for('log_in', login_msg='No user database found. Please Sign Up first.'))
    except Exception as e:
        logger.error(f"Error during login: {e}")
        return redirect(url_for('log_in', login_msg='An error occurred during login. Check server logs.'))

    return redirect(url_for('log_in', login_msg="Invalid credentials. Please try again."))


@app.route('/predict_page', methods=['GET'])
def predict_page():
    """Gated page for the URL input form (predict.html)"""
    current_year = datetime.now().year
    return render_template('predict.html', login_msg=request.args.get('login_msg', ''), current_year=current_year)

@app.route('/about', methods=['GET'])
def about():
    """Simple About Us page (about.html)"""
    current_year = datetime.now().year
    return render_template('about.html', current_year=current_year)

@app.route('/predict', methods=['POST'])
def predict():
    """Placeholder: Manual text input is disabled in the new flow."""
    return redirect(url_for('predict_page', login_msg='Manual text input is disabled. Please use the URL analyzer.'))

@app.route('/scrape_predict', methods=['POST'])
def scrape_predict():
    """Handles web scraping, analysis, and displays results."""
    url = request.form.get('job_url', '').strip()
    if not url:
        return redirect(url_for('predict_page', login_msg='Please provide a URL for analysis.'))

    # 1. Fetch the webpage content
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status() 
    except requests.exceptions.RequestException as e:
        logger.error(f"Error fetching URL {url}: {e}")
        return redirect(url_for('predict_page', login_msg=f'Error fetching URL: {e}'))

    # 2. Parse the HTML content and extract text
    soup = BeautifulSoup(response.content, 'html.parser')
    text = extract_linkedin_job_text(soup)

    if not text or len(text) < 50:
        return redirect(url_for('predict_page', login_msg='Could not extract enough text (minimum 50 characters) from the provided URL. The website might be blocking the scraper, or the HTML structure may have changed.'))

    # 3. Analyze and score
    analysis = analyze_job_text(text)
    score = 0
    score += len(analysis['red_flags']) * 30
    score += len(analysis['suspicious_words']) * 15
    if analysis['text_length'] < 50:
        score += 20
    if analysis['word_count'] < 10:
        score += 25
    confidence = min(max(score, 10), 99)
    if score > 60:
        result = "Likely Fake Job Post"
    elif score > 30:
        result = "Suspicious - Review Carefully"
    else:
        result = "Likely Legitimate"

    save_prediction(url, result, confidence) 

    # 4. Render results
    current_year = datetime.now().year
    return render_template('results.html',
                           result=result,
                           confidence=confidence,
                           analysis=analysis,
                           original_text=text[:500] + ('...' if len(text) > 500 else ''),
                           source_url=url,
                           current_year=current_year)

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=True)