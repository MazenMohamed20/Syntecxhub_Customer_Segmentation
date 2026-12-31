"""Tests for the clustering pipeline.

Run from the repository root:

    python -m unittest discover -s tests -v
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(
    0,
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."),
)

import main  # noqa: E402


class DataTests(unittest.TestCase):

    def test_dataset_shape(self):
        data = main.load_data()

        self.assertEqual(data.shape, (200, 5))
        for feature in main.FEATURES:
            self.assertIn(feature, data.columns)


class ScalingTests(unittest.TestCase):

    def test_each_feature_is_standardised(self):
        data = main.load_data()
        _, x = main.scale_features(data)

        self.assertAlmostEqual(float(np.mean(x[:, 0])), 0.0, places=6)
        self.assertAlmostEqual(float(np.std(x[:, 0])), 1.0, places=6)


class ElbowTests(unittest.TestCase):

    def test_inertia_falls_as_k_grows(self):
        data = main.load_data()
        _, x = main.scale_features(data)
        wcss = main.elbow_inertias(x)

        self.assertEqual(len(wcss), 10)
        for smaller, larger in zip(wcss, wcss[1:]):
            self.assertLess(larger, smaller)


class ClusterTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.data = main.load_data()
        cls.scaler, cls.x = main.scale_features(cls.data)
        cls.kmeans, cls.labels = main.fit_clusters(cls.x)
        cls.clustered, cls.profiles = main.cluster_profiles(cls.data, cls.labels)
        cls.scores = main.quality_scores(cls.x, cls.labels)

    def test_five_clusters(self):
        self.assertEqual(len(set(self.labels.tolist())), 5)
        self.assertEqual(len(self.clustered), 200)
        self.assertIn("Cluster", self.clustered.columns)

    def test_quality_scores_match_the_readme(self):
        self.assertAlmostEqual(self.scores["silhouette"], 0.4085, places=4)
        self.assertAlmostEqual(self.scores["davies_bouldin"], 0.8890, places=4)
        self.assertAlmostEqual(self.scores["calinski_harabasz"], 123.4187, places=4)

    def test_cluster_profiles_match_the_readme(self):
        incomes = sorted(round(float(v), 1) for v in self.profiles["Annual Income (k$)"])

        self.assertEqual(incomes, [26.1, 47.6, 54.3, 86.1, 89.8])

    def test_centroids_come_back_in_the_original_units(self):
        centroids = self.scaler.inverse_transform(self.kmeans.cluster_centers_)

        self.assertEqual(centroids.shape, (5, 3))
        self.assertTrue((centroids[:, 0] > 15).all())
        self.assertTrue((centroids[:, 0] < 80).all())


if __name__ == "__main__":
    unittest.main()
