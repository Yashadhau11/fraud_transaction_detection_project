import joblib
import numpy as np

# Load trained model
model = joblib.load("model/fraud_model.pkl")

print("Model loaded successfully!")
print("You can now test transactions.\n")

while True:
    amount_input = input("Enter transaction amount (or 'q' to quit): ")

    if amount_input.lower() == 'q':
        print("Exiting...")
        break

    try:
        amount = float(amount_input)

        # Prepare input for model
        features = np.array([[amount]])
        prediction = model.predict(features)[0]

        if prediction == 1:
            print("⚠️ Prediction: FRAUD TRANSACTION\n")
        else:
            print("✅ Prediction: LEGIT TRANSACTION\n")

    except ValueError:
        print("Invalid input. Please enter a number.\n")
