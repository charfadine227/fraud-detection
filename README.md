# 💳 Fraud Detection System

##  Description
Application web basée sur Flask permettant de détecter les fraudes bancaires en temps réel grâce au Machine Learning.

##  Technologies
- Flask
- Scikit-learn
- XGBoost
- SMOTE (imbalanced-learn)
- SHAP
- SQLite
- Matplotlib

##  Fonctionnalités
- Prédiction de fraude en temps réel
- API REST (/predict, /stats, /history)
- Dashboard avec statistiques
- Historique des prédictions
- Visualisation ROC
- Interprétabilité avec SHAP

##  Modèles utilisés
- Logistic Regression
- Random Forest
- XGBoost

##  Évaluation
- AUC-ROC
- F1-score
- Matrice de confusion

## ▶️ Installation

```bash
pip install -r requirements.txt
python run.py# détection-fraude
