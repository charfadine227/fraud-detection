import pandas as pd
import joblib
import json

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    confusion_matrix
)

from imblearn.over_sampling import SMOTE

# Charger dataset
data = pd.read_csv("../data/creditcard.csv")

# Séparation features / target
X = data.drop("Class", axis=1)
y = data["Class"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# SMOTE
sm = SMOTE(random_state=42)
X_train, y_train = sm.fit_resample(X_train, y_train)

# Modèle
model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

# Metrics
report = classification_report(y_test, y_pred, output_dict=True)
cm = confusion_matrix(y_test, y_pred)

# Stats JSON
stats = {
    "auc_roc": round(roc_auc_score(y_test, y_proba), 4),
    "precision": round(report["1"]["precision"], 4),
    "recall": round(report["1"]["recall"], 4),
    "f1_score": round(report["1"]["f1-score"], 4),
    "confusion_matrix": cm.tolist()
}

# Sauvegarde modèle
joblib.dump(model, "../app/models/saved_model.pkl")

# Sauvegarde stats
with open("../app/models/model_stats.json", "w") as f:
    json.dump(stats, f)

print("✅ Training terminé")