"""O-fit (spec §4.4 / E03): LSL at layer 0 — diagonal GMM density-ratio score.

A positive diagonal GMM (K=16) is fit on inc1 (phase-2) patch embeddings and a
negative diagonal GMM (K=16) on patch embeddings of a label-agnostic random
sample of phase-1 train inputs.  The ownership score is
``a_j = sigmoid(log p+ - log p-)``; the claim set is ``a_j > 0.5``.

Patch embeddings are the front-end output (before the first block), the same
features the policy's pre-branch features use.  The GMM is
``sklearn.mixture.GaussianMixture(covariance_type='diag', n_components=16,
random_state=0)`` (spec: "fit with sklearn, seed 0").
"""

from __future__ import annotations

import numpy as np
from sklearn.mixture import GaussianMixture

K_COMPONENTS = 16
SEED = 0
SCORE_CHUNK = 8192


class DiagonalGMM:
    """``GaussianMixture(covariance_type='diag')`` with a chunked scorer."""

    def __init__(self, K: int = K_COMPONENTS, seed: int = SEED):
        self.K = K
        self.seed = seed
        self.model = None

    def fit(self, X: np.ndarray) -> "DiagonalGMM":
        X = np.asarray(X, dtype=np.float64)
        assert X.ndim == 2 and X.shape[0] >= self.K, (
            f"DiagonalGMM.fit needs [N, d] with N >= K={self.K}, got {X.shape}")
        self.model = GaussianMixture(n_components=self.K, covariance_type="diag",
                                     random_state=self.seed).fit(X)
        self.K = int(self.model.n_components)
        return self

    def log_density(self, X: np.ndarray) -> np.ndarray:
        """``[N]`` log density (logsumexp over components)."""
        X = np.asarray(X, dtype=np.float64)
        assert self.model is not None, "fit() first"
        out = np.empty(X.shape[0], dtype=np.float64)
        for s in range(0, X.shape[0], SCORE_CHUNK):
            out[s:s + SCORE_CHUNK] = self.model.score_samples(X[s:s + SCORE_CHUNK])
        assert np.all(np.isfinite(out)), "non-finite GMM log density"
        return out

    # attributes used by tests / records
    @property
    def means(self) -> np.ndarray:
        return self.model.means_

    @property
    def covariances(self) -> np.ndarray:
        return self.model.covariances_


class OfitModel:
    """O-fit ownership scorer: ``score(patches) -> [N]`` in (0, 1)."""

    def __init__(self, pos: DiagonalGMM, neg: DiagonalGMM):
        self.pos = pos
        self.neg = neg

    def score(self, patches: np.ndarray) -> np.ndarray:
        lp = self.pos.log_density(patches)
        ln = self.neg.log_density(patches)
        diff = np.clip(lp - ln, -709.0, 709.0)
        return 1.0 / (1.0 + np.exp(-diff))

    def claim_mask(self, patches: np.ndarray) -> np.ndarray:
        """``[N]`` bool: patches with ``a_j > 0.5`` (density ratio > 0)."""
        return self.score(patches) > 0.5
