from src.preprocess import load_and_preprocess
from src.train import train_model
from src.evaluate import evaluate_model
from src.predict import predict_message

import joblib

if __name__ == "__main__":
    print("🔄 Loading & preprocessing data...")
    X_train, X_test, y_train, y_test, vectorizer = load_and_preprocess()

    print("🛠 Training model...")
    model = train_model(X_train, y_train)

    # Save vectorizer
    joblib.dump(vectorizer, "vectorizer.pkl")

    print("📈 Evaluating model...")
    evaluate_model(model, X_test, y_test)

    # Sample test
    sample = "Win a free iPhone now!!!"
    print("\n✉️ Sample Prediction:", predict_message(sample))

from src.predict import predict_message


# Ask user for input
while True:
    user_input = input("\nEnter an email/message (or type 'exit' to quit): ")
    if user_input.lower() == "exit":
        break
    result = predict_message(user_input)   # ✅ use predict_message, not predict_email
    print(f"Prediction: {result}")



