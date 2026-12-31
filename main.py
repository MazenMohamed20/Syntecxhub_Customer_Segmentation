import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

FEATURES = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']

N_CLUSTERS = 5


def load_data(path=BASE_DIR / "Mall_Customers.csv"):
    data = pd.read_csv(path)
    print("Dataset loaded successfully.")

    return data


def scale_features(data):
    """Standardise the three features; the scaler is kept for the centroids."""
    scaler = StandardScaler()
    x = scaler.fit_transform(data[FEATURES])
    print("Features standardized successfully.")

    return scaler, x


def elbow_inertias(x, max_k=10):
    """WCSS for k = 1 to max_k: the numbers behind the elbow plot."""
    wcss = []

    for i in range(1, max_k + 1):
        kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
        kmeans.fit(x)
        wcss.append(kmeans.inertia_)

    return wcss


def fit_clusters(x, n_clusters=N_CLUSTERS):
    kmeans = KMeans(n_clusters=n_clusters, init='k-means++', random_state=42)
    labels = kmeans.fit_predict(x)
    print("KMeans clustering completed successfully.")

    return kmeans, labels


def cluster_profiles(data, labels):
    """The data with a Cluster column, and the mean of each cluster."""
    clustered = data.copy()
    clustered['Cluster'] = labels

    return clustered, clustered.groupby('Cluster').mean(numeric_only=True)


def quality_scores(x, labels):
    return {
        'silhouette': silhouette_score(x, labels),
        'davies_bouldin': davies_bouldin_score(x, labels),
        'calinski_harabasz': calinski_harabasz_score(x, labels),
    }


def plot_clusters(data, kmeans, scaler):
    """The two figures the script shows: segments, then segments with centroids."""
    plt.figure(figsize=(10, 6))
    plt.scatter(
        data['Annual Income (k$)'],
        data['Spending Score (1-100)'],
        c=data['Cluster'],
        cmap='viridis'
    )
    plt.xlabel('Annual Income')
    plt.ylabel('Spending Score')
    plt.title('Customer Segments')
    plt.show()

    centroids = scaler.inverse_transform(kmeans.cluster_centers_)

    plt.figure(figsize=(10, 6))
    plt.scatter(
        data['Annual Income (k$)'],
        data['Spending Score (1-100)'],
        c=data['Cluster'],
        cmap='viridis'
    )
    plt.scatter(centroids[:, 1], centroids[:, 2], s=300, marker='X')
    plt.xlabel('Annual Income (k$)')
    plt.ylabel('Spending Score (1-100)')
    plt.title('Customer Segmentation using K-Means')
    plt.show()

    return centroids


def main():
    data = load_data()
    scaler, x = scale_features(data)

    elbow_inertias(x)  # the elbow numbers; the plot itself is not shown

    kmeans, labels = fit_clusters(x)
    data, profiles = cluster_profiles(data, labels)

    print(f"\nCluster profiles:\n{profiles}")

    centroids = plot_clusters(data, kmeans, scaler)
    print(f"Centroids:\n{centroids}")

    pd.set_option('display.max_columns', None)
    print(profiles)

    data.to_csv(BASE_DIR / "Customer_Segmentation_Result.csv", index=False)
    print("Clustered dataset saved to 'Customer_Segmentation_Result.csv'.")

    scores = quality_scores(x, labels)
    print(f"Silhouette Score: {scores['silhouette']:.4f}")
    print(f"Davies-Bouldin Score: {scores['davies_bouldin']:.4f}")
    print(f"Calinski-Harabasz Score: {scores['calinski_harabasz']:.4f}")


if __name__ == "__main__":
    main()
