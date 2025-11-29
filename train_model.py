import os
import glob
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

DATA_DIR = "data"
MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)

def load_all_pkl():
    files = glob.glob(os.path.join(DATA_DIR, "*.pkl"))
    if not files:
        raise Exception("No .pkl files found in 'data' folder!")

    df_list = []
    for f in files:
        print("Loading:", f)
        df = pd.read_pickle(f)
        df_list.append(df)

    df = pd.concat(df_list, ignore_index=True)
    print("Total rows loaded:", len(df))
    return df

def main():
    df = load_all_pkl()

    if "TX_AMOUNT" not in df.columns or "TX_FRAUD" not in df.columns:
        raise Exception("Dataset must have 'TX_AMOUNT' and 'TX_FRAUD' columns")

    X = df[["TX_AMOUNT"]]   
    y = df["TX_FRAUD"]   

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=200, random_state=42)

    print("Training model...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("\nAccuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    model_path = os.path.join(MODEL_DIR, "fraud_model.pkl")
    joblib.dump(model, model_path)
    print("\nModel saved at:", model_path)

if __name__ == "__main__":
    main()
