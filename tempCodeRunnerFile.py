import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score

script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, "wdbc.data.mb.csv")

data = pd.read_csv(
    csv_path,
    header=None,
    encoding="utf-8-sig"
)

X = data.iloc[:, :-1].values.astype(float)
Y = data.iloc[:, -1].values

def normalize_minmax(X):
    min = np.min(X, axis=0)
    max = np.max(X, axis=0)
    return (X - min) / (max - min)

def distance(a, b):
    diff = a - b
    return np.sqrt(np.sum(diff * diff))

def knn_classify(model_set, model_responses, sample_point, k):
    dist = [distance(sample_point, row) for row in model_set]
    indx = np.argsort(dist)[:k]
    lbls = [model_responses[i] for i in indx]
    return Counter(lbls).most_common(1)[0][0]


X_norm = normalize_minmax(X)

model_set, evaluation_set, model_responses, evaluation_responses = train_test_split(
    X_norm, 
    Y, 
    test_size=0.3, 
    random_state=42, 
    stratify=Y
)


def knn_results(model_set, model_responses, evaluation_set, evaluation_responses, neighbor_values):
    results = {}
    for k_neighbor in neighbor_values:
        pred = [knn_classify(model_set, model_responses, x, k_neighbor) 
                for x in evaluation_set]
        acc = accuracy_score(evaluation_responses, pred)
        cm = confusion_matrix(evaluation_responses, pred, labels=[1, -1])
        
        results[k_neighbor] = {"accuracy": acc, "confusion_matrix": cm}
        
        print(f"\nK = {k_neighbor}")
        print("Accuracy:", round(acc * 100, 2), "%")
        print("Confusion Matrix:\n", cm)
    return results


neighbor_values = [1, 3, 5, 7, 9]
results = knn_results(model_set, model_responses, evaluation_set, evaluation_responses, neighbor_values)

plt.figure(figsize=(6,5))

plt.plot(neighbor_values, 
         [results[k_neighbor]["accuracy"] 
                           for k_neighbor in neighbor_values],
         linestyle='-', 
         marker='o', 
         markersize=7,
         linewidth=2
         )

plt.title("kNN Accuracy vs K")
plt.xlabel("Number of Neighbors (K)")
plt.ylabel("Accuracy")
plt.xticks(neighbor_values)
plt.grid(True, linestyle=":", alpha=0.7)
plt.show()
