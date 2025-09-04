from sklearn.naive_bayes import MultinomialNB
import joblib

def train_model(X_train, y_train, save_path="spam_model.pkl"):
    model = MultinomialNB()
    model.fit(X_train, y_train)
    joblib.dump(model, save_path)
    print(f"✅ Model saved to {save_path}")
    return model
