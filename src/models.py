"""The two regime models: a Gaussian HMM and a statistical jump model.

Both are used the same way:
    model.fit(X_train)            -> learn what bull and bear markets look like
    model.online_states(X)        -> label each day using ONLY data up to that day

`online_states` is the part most student projects get wrong. hmmlearn's `predict` (Viterbi) and
`predict_proba` (forward-backward) both look at the whole sequence, so the label for March 2008
would use data from April 2008. That is lookahead bias. Here both models run a forward-only pass.
"""
import numpy as np
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from sklearn.cluster import KMeans


class Scaler:
    """Standardize features with the TRAINING mean and std (never the test data's)."""

    def fit(self, X):
        self.mean, self.std = X.mean(axis=0), X.std(axis=0) + 1e-12
        return self

    def transform(self, X):
        return (X - self.mean) / self.std


class HMMRegimes:
    """Gaussian HMM: each regime has its own mean and covariance of features, plus a matrix of
    probabilities for switching between regimes from one day to the next."""

    def __init__(self, n_regimes=2, seeds=5):
        self.n, self.seeds = n_regimes, seeds

    def fit(self, X):
        self.scaler = Scaler().fit(X)
        Z = self.scaler.transform(X)
        best = None
        for seed in range(self.seeds):        # EM can get stuck, so try several starts
            m = GaussianHMM(self.n, covariance_type="full", n_iter=200, random_state=seed)
            m.fit(Z)
            score = m.score(Z)
            if best is None or score > best[0]:
                best = (score, m)
        self.model = best[1]
        return self

    def online_states(self, X):
        """Forward filter: P(regime on day t | data up to day t), then pick the most likely."""
        Z = self.scaler.transform(X)
        m = self.model
        log_emit = np.column_stack([
            multivariate_normal.logpdf(Z, m.means_[k], m.covars_[k], allow_singular=True)
            for k in range(self.n)
        ])
        log_A = np.log(m.transmat_ + 1e-300)
        alpha = np.log(m.startprob_ + 1e-300) + log_emit[0]
        states = np.empty(len(Z), dtype=int)
        states[0] = alpha.argmax()
        for t in range(1, len(Z)):
            alpha = log_emit[t] + logsumexp(alpha[:, None] + log_A, axis=0)
            alpha -= logsumexp(alpha)
            states[t] = alpha.argmax()
        return states


class JumpModel:
    """Statistical jump model: cluster days into regimes, but pay a penalty `lam` every time the
    regime changes. It minimises

        sum_t ||x_t - center[s_t]||^2  +  lam * (number of days where s_t != s_{t-1})

    lam = 0 is plain k-means (regimes can flip every day). A larger lam gives fewer, longer regimes.
    """

    def __init__(self, lam, n_regimes=2, n_init=10, max_iter=30):
        self.lam, self.n, self.n_init, self.max_iter = lam, n_regimes, n_init, max_iter

    def _losses(self, Z, centers):
        return ((Z[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)

    def _best_path(self, losses):
        """Dynamic programming (Viterbi-style): the regime sequence with the lowest total cost."""
        # Plain Python lists: with only 2-3 regimes this is much faster than tiny numpy arrays.
        L = losses.tolist()
        T, K, lam = len(L), len(L[0]), self.lam
        V = L[0][:]
        back = [None] * T
        for t in range(1, T):
            j_best = min(range(K), key=V.__getitem__)    # best regime yesterday
            switch = V[j_best] + lam                     # cost of arriving by switching from it
            back[t] = [k if V[k] <= switch else j_best for k in range(K)]
            V = [L[t][k] + min(V[k], switch) for k in range(K)]
        path = np.empty(T, dtype=int)
        path[-1] = min(range(K), key=V.__getitem__)
        for t in range(T - 1, 0, -1):
            path[t - 1] = back[t][path[t]]
        return path, min(V)

    def fit(self, X):
        self.scaler = Scaler().fit(X)
        Z = self.scaler.transform(X)
        best = None
        for seed in range(self.n_init):
            centers = KMeans(self.n, n_init=1, random_state=seed).fit(Z).cluster_centers_
            labels = None
            for _ in range(self.max_iter):            # alternate: best path, then new centers
                new_labels, cost = self._best_path(self._losses(Z, centers))
                if labels is not None and (new_labels == labels).all():
                    break
                labels = new_labels
                for k in range(self.n):
                    if (labels == k).any():
                        centers[k] = Z[labels == k].mean(axis=0)
            if best is None or cost < best[0]:
                best = (cost, centers.copy(), labels.copy())
        _, self.centers, self.train_labels = best
        return self

    def online_states(self, X):
        """Forward pass only: on day t, the regime at the end of the cheapest path up to day t."""
        losses = self._losses(self.scaler.transform(X), self.centers)
        V = losses[0].copy()
        states = np.empty(len(losses), dtype=int)
        states[0] = V.argmin()
        for t in range(1, len(losses)):
            V = losses[t] + np.minimum(V, V.min() + self.lam)
            V -= V.min()
            states[t] = V.argmin()
        return states
