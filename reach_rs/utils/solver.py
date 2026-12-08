import numpy as np

class PIDLagrangianUpdater:

    def __init__(self, init_lag, K, max_lag=100, min_integral_coef=-0.3):
        super().__init__()
        if np.isscalar(K):
            (self.KP, self.KI, self.KD) = (0.0, K, 0.0)
        else:
            (self.KP, self.KI, self.KD) = K
        self.error_old = 0.0
        self.error_integral = 0.0
        self.lag = init_lag
        self.max_lag = max_lag
        self.min_integral = min_integral_coef / self.KI

    def update(self, curr_cost, thres):
        error_new = np.mean(curr_cost - thres)
        error_diff = max(0, error_new - self.error_old)
        self.error_integral = max(self.min_integral, self.error_integral + error_new)
        self.error_old = error_new
        self.lag = max(0, self.KP * error_new + self.KI * self.error_integral + self.KD * error_diff)
        self.lag = min(self.lag, self.max_lag)

    def get_lagrg(self):
        return self.lag
