import kagglehub
import shutil
import os

path = kagglehub.dataset_download("mlg-ulb/creditcardfraud")

print("Téléchargé ici :", path)

# Copier le CSV au bon endroit
for file in os.listdir(path):
    if file.endswith(".csv"):
        shutil.copy(os.path.join(path, file), "data/creditcard.csv")