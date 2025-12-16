import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score

# Load WDBC dataset from the local directory
current_dir = os.path.dirname(os.path.abspath(__file__))
wdbc_csv_path = os.path.join(current_dir, "wdbc.data.mb.csv")

wdbc_data = pd.read_csv(
    wdbc_csv_path,
    header=None,
    encoding="utf-8-sig"
)

# Separate feature vectors and class labels
features = wdbc_data.iloc[:, :-1].values.astype(float)
labels = wdbc_data.iloc[:, -1].values


# Apply min-max normalization to feature values
def min_max_normalize(data):
    min_values = np.min(data, axis=0)
    max_values = np.max(data, axis=0)
    return (data - min_values) / (max_values - min_values)


# Compute Euclidean distance between two points
def euclidean_distance(point_a, point_b):
    diff = point_a - point_b
    return np.sqrt(np.sum(diff ** 2))


# Classify a single sample using k-Nearest Neighbors
def knn_classify(training_data, training_labels, sample_point, num_neighbors):
    distances = [euclidean_distance(sample_point, row) for row in training_data]
    nearest_indices = np.argsort(distances)[:num_neighbors]
    nearest_labels = [training_labels[i] for i in nearest_indices]
    return Counter(nearest_labels).most_common(1)[0][0]


# Normalize feature data using min-max scaling
normalized_features = min_max_normalize(features)


# Split data into training and testing sets
training_data, testing_data, training_labels, testing_labels = train_test_split(
    normalized_features,
    labels,
    test_size=0.3,
    random_state=42,
    stratify=labels
)


# Evaluate kNN performance for multiple K values
def evaluate_knn(
    training_data,
    training_labels,
    testing_data,
    testing_labels,
    k_values
):
    evaluation_results = {}

    for k in k_values:
        # Predict labels for the testing set
        predictions = [
            knn_classify(training_data, training_labels, x, k)
            for x in testing_data
        ]

        # Compute accuracy and confusion matrix
        accuracy = accuracy_score(testing_labels, predictions)
        conf_matrix = confusion_matrix(testing_labels, predictions, labels=[1, -1])

        evaluation_results[k] = {
            "accuracy": accuracy,
            "confusion_matrix": conf_matrix
        }

        print(f"\nK = {k}")
        print("Accuracy:", round(accuracy * 100, 2), "%")
        print("Confusion Matrix:\n", conf_matrix)

    return evaluation_results


# Define K values to test
k_values = [1, 3, 5, 7, 9]
results = evaluate_knn(
    training_data,
    training_labels,
    testing_data,
    testing_labels,
    k_values
)


# Plot accuracy versus number of neighbors
plt.figure(figsize=(6, 5))
plt.plot(
    k_values,
    [results[k]["accuracy"] for k in k_values],
    linestyle='-',
    marker='o',
    markersize=7,
    linewidth=2
)

plt.title("kNN Accuracy vs Number
