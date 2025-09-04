# src/preprocess.py
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split

def load_and_preprocess():
    # Read the dataset (tab-separated file)
    df = pd.read_csv("data/spam.csv", sep='\t', header=None, names=["label", "message"])

    # Encode labels: ham=0, spam=1
    df["label"] = df["label"].map({"ham": 0, "spam": 1})

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        df["message"], df["label"], test_size=0.2, random_state=42
    )

    # Vectorize text
    vectorizer = CountVectorizer()
    X_train = vectorizer.fit_transform(X_train)
    X_test = vectorizer.transform(X_test)

    return X_train, X_test, y_train, y_test, vectorizer
