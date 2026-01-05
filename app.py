from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)
model = joblib.load("model/salary_model.pkl")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = {
        "Age": int(request.form["age"]),
        "Gender": request.form["gender"],
        "Education Level": request.form["education"],
        "Job Title": request.form["job"],
        "Years of Experience": float(request.form["experience"])
    }

    df = pd.DataFrame([data])
    prediction = model.predict(df)[0]

    return render_template(
        "index.html",
        prediction=round(prediction, 2),
        data=data
    )

if __name__ == "__main__":
	app.run(debug=True, port=5001)

