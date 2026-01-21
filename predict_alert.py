import joblib

# Load trained model
model = joblib.load("model.pkl")

# New weather input (example)
temperature = 27
humidity = 95
wind_speed = 22

prediction = model.predict([[temperature, humidity, wind_speed]])

if prediction[0] == 1:
    print("🚨 ALERT: High risk of extreme rainfall / flood!")
else:
    print("✅ Weather condition is normal")
