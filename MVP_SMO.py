import numpy as np


class MVP_SMO:
    def __init__(
        self,
        X,
        y,
        C: float = 1.0,
        K=None,
        max_iter: int = 10_000,
        tol: float = 1e-4,
    ):
        self.X = np.asarray(X, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64)
        self.C = float(C)

        # Kernel K(x_i, x_j) por defecto producto interno (SVM lineal)
        self.K = (lambda x1, x2: float(np.dot(x1, x2))) if K is None else K
        
        self.max_iter = max_iter
        self.tol = tol

        l = self.y.shape[0]

        #Inicializo valores
        self.alpha = np.zeros(l, dtype=np.float64)   # alpha^0 = 0
        self.grad = -np.ones(l, dtype=np.float64)   # grad f(alpha^0) = -e
        
        self.b = 0.0
        self.A = None

    def _Q_col(self, idx: int) -> np.ndarray:
        x_idx = self.X[idx]
        k_col = np.array([self.K(x_r, x_idx) for x_r in self.X], dtype=np.float64)
        return self.y * self.y[idx] * k_col

    def step(self) -> bool:
        eps = 1e-12
        scores = -self.grad / self.y  # -(grad f(alpha^k))_m / y_m

        # Conjuntos R(alpha^k) y S(alpha^k)
        R = ((self.y == 1) & (self.alpha < self.C - eps)) | ((self.y == -1) & (self.alpha > eps))
        S = ((self.y == -1) & (self.alpha < self.C - eps)) | ((self.y == 1) & (self.alpha > eps))

        if not np.any(R) or not np.any(S):
            return False

        R_idx = np.flatnonzero(R)
        S_idx = np.flatnonzero(S)

        # Selección MVP: W = {i, j}
        i = int(R_idx[np.argmax(scores[R_idx])])
        j = int(S_idx[np.argmin(scores[S_idx])])

        # Criterio de parada KKT
        if scores[i] - scores[j] <= self.tol:
            return False

        # Columnas Q_i y Q_j
        Q_i = self._Q_col(i)
        Q_j = self._Q_col(j)

        # Resolución analítica del subproblema restringido a W = {i, j}
        t_min_i, t_max_i = (-self.alpha[i], self.C - self.alpha[i]) if self.y[i] == 1 else (self.alpha[i] - self.C, self.alpha[i])
        t_min_j, t_max_j = (self.alpha[j] - self.C, self.alpha[j]) if self.y[j] == 1 else (-self.alpha[j], self.C - self.alpha[j])
        t_min = max(t_min_i, t_min_j)
        t_max = min(t_max_i, t_max_j)

        d2psi_0 = Q_i[i] + Q_j[j] - 2.0 * self.y[i] * self.y[j] * Q_i[j]
        if d2psi_0 > 0.0:
            t_bar = float(np.clip((scores[i] - scores[j]) / d2psi_0, t_min, t_max))
        else:
            t_bar = float(t_max)

        alpha_i_new = float(np.clip(self.alpha[i] + self.y[i] * t_bar, 0.0, self.C))
        alpha_j_new = float(np.clip(self.alpha[j] - self.y[j] * t_bar, 0.0, self.C))

        delta_i = alpha_i_new - self.alpha[i]
        delta_j = alpha_j_new - self.alpha[j]

        # Actualización de multiplicadores y gradiente
        self.alpha[i] = alpha_i_new
        self.alpha[j] = alpha_j_new
        self.grad += delta_i * Q_i + delta_j * Q_j
        return True

    def _compute_bias(self) -> float:
        """Recupera el sesgo b mediante las condiciones KKT."""
        eps = 1e-8
        scores = -self.grad / self.y
        free = (self.alpha > eps) & (self.alpha < self.C - eps)
        if np.any(free):
            return float(np.mean(scores[free]))

        R = ((self.y == 1) & (self.alpha < self.C - eps)) | ((self.y == -1) & (self.alpha > eps))
        S = ((self.y == -1) & (self.alpha < self.C - eps)) | ((self.y == 1) & (self.alpha > eps))
        low = np.max(scores[R]) if np.any(R) else 0.0
        high = np.min(scores[S]) if np.any(S) else 0.0
        return float(0.5 * (low + high))

    def fit(self):
        history = []
        for _ in range(self.max_iter):
            if not self.step():
                break
            history.append(self.alpha.copy())

        self.A = np.array(history) if history else self.alpha[None, :].copy()
        self.b = self._compute_bias()
        return self

    def objective_function(self, alpha=None) -> float:
        #F.O. f(alpha) = 0.5 * alpha^T Q alpha - e^T alpha
        if alpha is None:
            return float(0.5 * np.dot(self.alpha, self.grad - 1.0))

        alpha = np.asarray(alpha, dtype=np.float64)
        nz = np.flatnonzero(alpha > 0.0)
        if nz.size == 0:
            return 0.0

        ay = alpha[nz] * self.y[nz]
        X_nz = self.X[nz]
        K_sub = np.array([[self.K(x_r, x_s) for x_s in X_nz] for x_r in X_nz], dtype=np.float64)
        return 0.5 * float(ay @ (K_sub @ ay)) - float(np.sum(alpha[nz]))

    def decision_function(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        nz = np.flatnonzero(self.alpha > 0.0)
        if nz.size == 0:
            return np.full(X.shape[0], self.b, dtype=np.float64)

        ay = self.alpha[nz] * self.y[nz]
        X_nz = self.X[nz]
        K_eval = np.array([[self.K(x, x_s) for x_s in X_nz] for x in X], dtype=np.float64)
        return K_eval @ ay + self.b

    def predict(self, X) -> np.ndarray:
        return np.where(self.decision_function(X) >= 0.0, 1.0, -1.0)