"""From-scratch NumPy models (Role D). No scikit-learn inside: only NumPy.
RidgeNP (closed form), SoftmaxNP (multinomial logistic regression, gradient descent), KMeansNP (k-means++ / Lloyd)."""
import numpy as np


class RidgeNP:
    """min ||y - Xw - b||^2 + alpha*||w||^2 ; intercept b is NOT penalised. Closed form via a linear solve."""
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        Xb = np.c_[np.ones(len(X)), X]
        P = self.alpha * np.eye(Xb.shape[1]); P[0, 0] = 0.0
        w = np.linalg.solve(Xb.T @ Xb + P, Xb.T @ y)
        self.intercept_, self.coef_ = w[0], w[1:]
        return self

    def predict(self, X):
        return X @ self.coef_ + self.intercept_


class SoftmaxNP:
    """Multinomial logistic regression. Objective = weighted mean cross-entropy + (lam/2)*||W||^2 (bias not penalised).
    With lam = 1/(C*n) it is the same objective as sklearn LogisticRegression(C); 'balanced' = n/(k*n_c) class weights.
    Optimised with damped Newton's method (exact Hessian + backtracking line search): the problem is convex but
    ill-conditioned (collinear sensors), where plain gradient descent needs >50,000 iterations."""
    def __init__(self, lam=1e-3, n_iter=100, class_weight=None, tol=1e-10):
        self.lam, self.n_iter, self.class_weight, self.tol = lam, n_iter, class_weight, tol

    @staticmethod
    def _softmax(Z):
        Z = Z - Z.max(1, keepdims=True); P = np.exp(Z); return P / P.sum(1, keepdims=True)

    def _loss(self, Xb, th, idx, sw, pen):
        P = self._softmax(Xb @ th)
        return -(sw * np.log(P[np.arange(len(idx)), idx] + 1e-15)).mean() + 0.5 * self.lam * (pen * th ** 2).sum()

    def fit(self, X, y):
        n, d = X.shape
        self.classes_ = np.unique(y); k = len(self.classes_)
        idx = np.searchsorted(self.classes_, y); Y = np.eye(k)[idx]
        sw = (n / (k * Y.sum(0)))[idx] if self.class_weight == "balanced" else np.ones(n)
        Xb = np.c_[np.ones(n), X]                                   # column 0 = intercept
        pen = np.ones((d + 1, k)); pen[0] = 0.0                     # intercept not penalised
        th = np.zeros((d + 1, k)); loss = self._loss(Xb, th, idx, sw, pen); self.loss_ = [loss]
        for _ in range(self.n_iter):
            P = self._softmax(Xb @ th)
            G = Xb.T @ ((P - Y) * sw[:, None]) / n + self.lam * pen * th
            H = np.zeros(((d + 1) * k, (d + 1) * k))
            for a in range(k):
                for b in range(k):
                    w = sw * (P[:, a] * (a == b) - P[:, a] * P[:, b]) / n
                    H[a*(d+1):(a+1)*(d+1), b*(d+1):(b+1)*(d+1)] = Xb.T @ (Xb * w[:, None])
            H += np.diag((self.lam * pen.T).ravel()) + 1e-8 * np.eye(len(H))   # 1e-8: softmax shift invariance
            step = np.linalg.solve(H, G.T.ravel()).reshape(k, d + 1).T
            t = 1.0
            while t > 1e-6:                                           # backtracking (Armijo) line search
                new = self._loss(Xb, th - t * step, idx, sw, pen)
                if new <= loss - 1e-4 * t * (G * step).sum(): break
                t /= 2
            th = th - t * step; done = abs(loss - new) < self.tol; loss = new; self.loss_.append(loss)
            if done: break
        self.intercept_, self.coef_ = th[0], th[1:]
        return self

    def predict_proba(self, X):
        return self._softmax(X @ self.coef_ + self.intercept_)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


class KMeansNP:
    """Lloyd's algorithm, k-means++ seeding, n_init restarts (best inertia kept). Never sees any label."""
    def __init__(self, k, n_init=10, max_iter=300, tol=1e-6, seed=42):
        self.k, self.n_init, self.max_iter, self.tol, self.seed = k, n_init, max_iter, tol, seed

    @staticmethod
    def _d2(X, C):
        return (X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None]

    def _init(self, X, rng):
        C = [X[rng.integers(len(X))]]
        for _ in range(self.k - 1):
            d = np.maximum(self._d2(X, np.array(C)).min(1), 0)
            C.append(X[rng.choice(len(X), p=d / d.sum())])
        return np.array(C)

    def fit(self, X):
        rng = np.random.default_rng(self.seed); best = None
        for _ in range(self.n_init):
            C = self._init(X, rng)
            for _ in range(self.max_iter):
                lab = self._d2(X, C).argmin(1)
                N = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(self.k)])
                shift = ((N - C) ** 2).sum(); C = N
                if shift < self.tol: break
            D = self._d2(X, C); lab = D.argmin(1); inertia = D[np.arange(len(X)), lab].sum()
            if best is None or inertia < best[0]: best = (inertia, C, lab)
        self.inertia_, self.cluster_centers_, self.labels_ = best
        return self

    def predict(self, X):
        return self._d2(X, self.cluster_centers_).argmin(1)
