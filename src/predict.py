# src/predict.py
import joblib

def predict_message(message: str):
    # Load trained model and vectorizer
    model = joblib.load("spam_model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")

    # Transform input
    message_vec = vectorizer.transform([message])

    # Predict
    prediction = model.predict(message_vec)[0]

    # Map result
    return "Spam" if prediction == 1 else "Not Spam"
