from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load the trained model
model = joblib.load('model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Collect all form data
    title = request.form.get('title', '')
    location = request.form.get('location', '')
    department = request.form.get('department', '')
    salary_range = request.form.get('salary_range', '')
    company_profile = request.form.get('company_profile', '')
    description = request.form.get('description', '')
    requirements = request.form.get('requirements', '')
    benefits = request.form.get('benefits', '')
    telecommuting = request.form.get('telecommuting', '')
    has_company_logo = request.form.get('has_company_logo', '')
    has_questions = request.form.get('has_questions', '')
    employment_type = request.form.get('employment_type', '')
    required_experience = request.form.get('required_experience', '')
    required_education = request.form.get('required_education', '')
    industry = request.form.get('industry', '')
    function = request.form.get('function', '')

    # Combine relevant text for prediction
    text_input = (
        title + ' ' + location + ' ' + department + ' ' + salary_range + ' ' +
        company_profile + ' ' + description + ' ' + requirements + ' ' + benefits +
        ' ' + employment_type + ' ' + required_experience + ' ' + required_education +
        ' ' + industry + ' ' + function
    )

    # Predict with model
    prediction = model.predict([text_input])[0]
    result = "🟢 Real Job Posting" if prediction == 0 else "🔴 Fake Job Posting"

    return render_template('index.html', prediction_text=result)

if __name__ == "__main__":
    app.run(debug=True)