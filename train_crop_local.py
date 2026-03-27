import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Load dataset (adjust path if needed)
CSV_PATH = os.path.join("data", "Crop_recommendation.csv")
df = pd.read_csv(CSV_PATH)

print("Data shape:", df.shape)
print(df.head())

# 2. Features and target
X = df.drop("label", axis=1)
y = df["label"]

# 3. Encode labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print("Crop classes:", label_encoder.classes_)

# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42
)

# 5. Train model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# 6. Evaluate
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print("Local model accuracy:", acc)

# 7. Save into models/ (overwrite old Kaggle pkls)
os.makedirs("models", exist_ok=True)

model_path = os.path.join("models", "crop_model.pkl")
encoder_path = os.path.join("models", "crop_label_encoder.pkl")

joblib.dump(model, model_path)
joblib.dump(label_encoder, encoder_path)

print("✅ Saved:")
print(" -", model_path)
print(" -", encoder_path)
