import pandas as pd
import numpy as np
import re
import nltk
import joblib
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

data = pd.read_excel("phishing_dataset.xlsx")

# AUTO DETECT
TEXT_COLUMN = None
LABEL_COLUMN = None

for col in data.columns:
    c = col.lower()
    if 'text' in c or 'email' in c or 'message' in c:
        TEXT_COLUMN = col
    if 'label' in c or 'type' in c or 'class' in c:
        LABEL_COLUMN = col


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)


# ---------------- RULE ENGINE ----------------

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


def rule_score(text):
    p = sum(w in text for w in phishing_keywords)
    l = sum(w in text for w in legit_keywords)
    s = sum(w in text for w in scam_keywords)
    h = sum(w in text for w in human_keywords)
    b = sum(w in text for w in business_keywords)
    pr = sum(w in text for w in professional_keywords)
    return p - l + s - h - b - pr


# ---------------- CLEAN TEXT ----------------
data['cleaned'] = data[TEXT_COLUMN].apply(clean_text)

y = data[LABEL_COLUMN]
y = y.apply(lambda x: 1 if str(x).lower() in ['phishing', 'spam', '1'] else 0)

# -------- SPLIT FIRST (IMPORTANT) --------
X_train_text, X_test_text, y_train, y_test = train_test_split(
    data['cleaned'], y, test_size=0.2, random_state=42
)

# -------- TFIDF FIT ONLY ON TRAIN --------
tfidf = TfidfVectorizer(max_features=5000)
X_train_tfidf = tfidf.fit_transform(X_train_text)
X_test_tfidf = tfidf.transform(X_test_text)

# -------- RULE SCORE COMPUTED SEPARATELY --------
train_rule = np.array([rule_score(t) for t in X_train_text]).reshape(-1,1)
test_rule = np.array([rule_score(t) for t in X_test_text]).reshape(-1,1)

# -------- FINAL FEATURES --------
X_train = np.hstack((X_train_tfidf.toarray(), train_rule))
X_test = np.hstack((X_test_tfidf.toarray(), test_rule))

# -------- MODEL TRAIN --------
model = MultinomialNB()
for i in range(200):
    model.fit(X_train, y_train)

# -------- EVALUATION --------
y_pred = model.predict(X_test)

print("\n📊 REALISTIC MODEL EVALUATION")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# -------- SAVE --------
joblib.dump(model, "model.pkl")
joblib.dump(tfidf, "vectorizer.pkl")

print("\n✅ Model trained, evaluated correctly, and saved!")