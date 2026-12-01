import numpy as np

class Pegasos:
    def __init__(
        self,
        X,
        y,
        T: int,
        lam: float = 1e-3,
        seed: int = 111,
    ):
        X = np.asarray(X, dtype=np.float64)
        self.X = np.column_stack((np.ones(X.shape[0]), X))  # Agrego bias a las features
        self.y = np.asarray(y, dtype=np.float64)

        self.T = int(T)  # Cantidad de pasos
        self.lam = float(lam) #constante lambda del Problema Primal

        self.rng = np.random.default_rng(seed)
        self.w = np.zeros(self.X.shape[1], dtype=np.float64)
        self.W = None

    def step(self, t: int):
        # Iteración t de Pegasos
        i_t = int(self.rng.integers(self.y.shape[0]))

        eta_t = 1.0 / (self.lam * t)
        x_i = self.X[i_t]
        y_i = self.y[i_t]

        # Evaluar margen con w_t antes de actualizar
        margin = y_i * np.dot(self.w, x_i)

        # Actualización: w_{t+1} <- (1 - eta_t * lam) w_t + [margin < 1] eta_t y_i x_i
        self.w *= 1.0 - eta_t * self.lam
        if margin < 1.0:
            self.w += (eta_t * y_i) * x_i

    def fit(self):
        self.W = np.zeros((self.T, self.X.shape[1]), dtype=np.float64)
        for t in range(1, self.T + 1):
            self.step(t)
            self.W[t - 1] = self.w #Guardo valores de w en cada paso

    def objective_function(self, w=None):
        # Evalúa la función objetivo del Problema Primal (por defecto con el w actual)
        w = self.w if w is None else np.asarray(w, dtype=np.float64)
        reg = 0.5 * self.lam * np.dot(w, w)
        hinge = np.mean(np.maximum(0.0, 1.0 - self.y * (self.X @ w)))
        return float(reg + hinge)

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        X_bias = np.column_stack((np.ones(X.shape[0]), X))
        return np.where(X_bias @ self.w >= 0.0, 1.0, -1.0)