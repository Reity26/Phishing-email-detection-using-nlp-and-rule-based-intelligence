from flask import Flask, render_template, request
import joblib
import numpy as np
import re
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

app = Flask(__name__)

model = joblib.load("model.pkl")
tfidf = joblib.load("vectorizer.pkl")

# ---------------- SAME RULE ENGINE AS TRAINING ----------------

phishing_keywords = [
    "urgent","verify","password","bank","account",
    "click","login","ssn","security","update",
    "confirm","winner","free","prize","link","payment"
]

legit_keywords = [
    "passport","tracking","file no","dispatched",
    "speed post","government","india","system generated"
]

scam_keywords = [
    "apply now","limited seats","final window","scholarship",
    "training fee","registration fee","google form","form link",
    "100% placement","certificate","promo code",
    "ibm","deloitte","kpmg","amazon"
]

human_keywords = [
    "sir","madam","hope you are doing well","request you",
    "kindly","thanks and regards","enrollment","semester",
    "syllabus","university","father","mother","medical"
]

business_keywords = [
    "payment pending","invoice","receipt","booking","reservation",
    "hotel","stay","order id","transaction id","bill amount",
    "subscription","tax invoice","gst","customer support","club"
]

professional_keywords = [
    "please elaborate",
    "further queries",
    "feel free to contact",
    "regarding",
    "clarify",
    "details",
    "course",
    "specialization",
    "mail",
    "contact us"
]

# ---------------------------------------------------------------

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)


def rule_score(text):
    p = sum(w in text for w in phishing_keywords)
    l = sum(w in text for w in legit_keywords)
    s = sum(w in text for w in scam_keywords)
    h = sum(w in text for w in human_keywords)
    b = sum(w in text for w in business_keywords)
    pr = sum(w in text for w in professional_keywords)

    return p - l + s - h - b - pr


@app.route('/', methods=['GET', 'POST'])
def home():
    result = ""
    if request.method == 'POST':
        email = request.form['email_content']
        cleaned = clean_text(email)

        vec = tfidf.transform([cleaned]).toarray()
        rule = np.array([[rule_score(cleaned)]])
        final = np.hstack((vec, rule))

        pred = model.predict(final)[0]
        prob = model.predict_proba(final)[0]

        if pred == 1:
            result = f"⚠️ Phishing / Scam Email (Confidence: {max(prob):.2f})"
        else:
            result = f"✅ Legitimate Email (Confidence: {max(prob):.2f})"

    return render_template('index.html', prediction=result)


if __name__ == '__main__':
    app.run(debug=True)