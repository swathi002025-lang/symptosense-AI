import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle

# -----------------------------
# FULL 9 FEATURE DATASET
# -----------------------------
data = {
    "fever":        [1,0,1,0,1,0,1,0],
    "cough":        [1,0,1,0,1,0,1,0],
    "headache":     [1,0,0,1,1,0,1,0],
    "fatigue":      [1,0,1,0,1,0,1,0],

    "leg_pain":     [0,1,0,1,0,1,0,1],
    "back_pain":    [0,1,0,1,0,1,0,1],
    "stomach_pain": [0,1,0,0,1,1,0,0],
    "chest_pain":   [0,0,0,1,1,0,1,0],
    "breathing":    [0,0,0,1,1,0,1,0],

    "disease": [
        "Flu",
        "Food Poisoning",
        "Cold",
        "Muscle Pain",
        "COVID Suspected",
        "Back Pain Issue",
        "Respiratory Infection",
        "General Weakness"
    ]
}

df = pd.DataFrame(data)

# FEATURES (IMPORTANT: 9 FEATURES ONLY)
X = df[[
    "fever", "cough", "headache", "fatigue",
    "leg_pain", "back_pain", "stomach_pain",
    "chest_pain", "breathing"
]]

y = df["disease"]

# TRAIN MODEL
model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X, y)

# SAVE MODEL
pickle.dump(model, open("model/disease_model.pkl", "wb"))

print("✅ Model retrained with 9 features successfully!")