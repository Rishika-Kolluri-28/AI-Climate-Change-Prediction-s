import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load data
data = pd.read_csv("data/weather.csv")

# Create label: 1 = Extreme Rainfall, 0 = Normal
data["risk"] = data["rainfall"].apply(lambda x: 1 if x >= 50 else 0)

X = data[["temperature", "humidity", "wind_speed"]]
y = data["risk"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "model.pkl")

print("✅ Model trained and saved successfully")
