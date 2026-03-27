import json

with open("models/disease/disease_labels.json", "r") as f:
    labels = json.load(f)

print("Total classes:", len(labels))