from flask import Blueprint, render_template, request
import json

from app.models.fraud_detector import FraudDetector
from app.models.database import db, Prediction

main = Blueprint("main", __name__)

detector = FraudDetector("app/models/saved_model.pkl")


@main.route("/")
def home():
    return render_template("index.html")
    currency=currency


@main.route("/predict", methods=["POST"])
def predict():
    try:
        amount = float(request.form["amount"])
        currency = request.form["currency"]
        time_input = request.form["time"]

        hours, minutes = map(int, time_input.split(":"))

        time = hours * 60 + minutes

        prediction, probability = detector.predict(amount, time)

        record = Prediction(
            amount=amount,
            prediction=int(prediction),
            probability=float(probability)
        )

        db.session.add(record)
        db.session.commit()

        return render_template(
         "result.html",
         prediction=prediction,
         amount=amount,
        time=time
        )

    except Exception as e:
        return str(e)
    try:
      amount = float(request.form["amount"])
    except:
     return "Erreur de saisie"


@main.route("/history")
def history():
    records = Prediction.query.order_by(Prediction.timestamp.desc()).limit(50).all()
    return render_template("history.html", history=records)
    currency=currency


@main.route("/stats")
def stats():
    with open("app/models/model_stats.json") as f:
        stats = json.load(f)

    return render_template("stats.html", stats=stats)
    currency=currency