from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load your ML model (make sure path is correct)
model = pickle.load(open("model/disease_model.pkl", "rb"))

# ---------------- HOME PAGE ----------------
@app.route('/')
def home():
    return render_template("index.html")


# ---------------- GUIDE PAGE ----------------
@app.route('/guide')
def guide():
    return render_template("guide.html")


# ---------------- HEALTH PROGRESS PAGE ----------------
@app.route('/health')
def health():
    return render_template("health.html")


# ---------------- CALENDAR PAGE ----------------
@app.route('/calendar')
def calendar():
    return render_template("calendar.html")


# ---------------- PREDICTION LOGIC ----------------
@app.route('/predict', methods=["POST"])
def predict():

    fever = int(request.form.get('fever', 0))
    cough = int(request.form.get('cough', 0))
    headache = int(request.form.get('headache', 0))
    fatigue = int(request.form.get('fatigue', 0))

    leg_pain = int(request.form.get('leg_pain', 0))
    back_pain = int(request.form.get('back_pain', 0))
    stomach_pain = int(request.form.get('stomach_pain', 0))
    chest_pain = int(request.form.get('chest_pain', 0))
    breathing = int(request.form.get('breathing', 0))

    # MODEL INPUT (IMPORTANT: keep order consistent)
    input_data = [[
        fever, cough, headache, fatigue,
        leg_pain, back_pain, stomach_pain,
        chest_pain, breathing
    ]]

    prediction = model.predict(input_data)[0]

    # UPDATED RISK SCORE (more symptoms = smarter logic)
    risk_score = (
        fever + cough + headache + fatigue +
        leg_pain + back_pain + stomach_pain +
        chest_pain + breathing
    ) * 11   # scaling to 0–100 range

    # ALERT SYSTEM
    alert = ""

    if chest_pain == 1 and breathing == 1:
        alert = "🚨 EMERGENCY: Possible heart/respiratory issue!"
    elif stomach_pain == 1:
        alert = "⚠ Digestive issue suspected"
    elif back_pain == 1 or leg_pain == 1:
        alert = "⚠ Muscle/joint pain detected"
    elif risk_score > 75:
        alert = "🚨 High Risk: Consult doctor immediately"
    else:
        alert = "🙂 Low risk, monitor symptoms"

    return render_template(
        "result.html",
        disease=prediction,
        risk=risk_score,
        alert=alert
    )


# ---------------- RUN SERVER ----------------
if __name__ == "__main__":
    app.run(debug=True)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)