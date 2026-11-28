# gmm.py
# Gaussian Mixture Model (GMM) clustering - my part

from sklearn.mixture import GaussianMixture

NAME = "gmm"


def baseline_model(seed=42):
    # el baseline: 4 clusters w full covariance, before any tuning
    return GaussianMixture(n_components=4, covariance_type="full", random_state=seed)
