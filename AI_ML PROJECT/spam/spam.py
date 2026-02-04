import pandas as pd
import re
import nltk

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

nltk.download("stopwords")


df = pd.read_csv("spam.csv", encoding="latin-1", sep="\t")

df.columns = ["label", "message"]


def clean_text(text):
    text = text.lower()
    text = re.sub("[^a-z]", " ", text)
    words = text.split()
    words = [w for w in words if w not in stopwords.words("english")]
    return " ".join(words)


df["clean_msg"] = df["message"].apply(clean_text)


X = df["clean_msg"]
y = df["label"]


vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = MultinomialNB()
model.fit(X_train, y_train)


y_pred = model.predict(X_test)


print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))


test_msg = ["Congratulations! You won a free prize. Click now!"]
test_vec = vectorizer.transform(test_msg)

print("\nTest Message:", test_msg[0])
print("Prediction:", model.predict(test_vec)[0])