import numpy as np
from scipy import stats


class LinearRegression:
    def __init__(self, X, y):
        X = np.array(X, dtype=float)
        y = np.array(y, dtype=float).reshape(-1)

        if X.ndim != 2:
            raise ValueError(f"X must be a 2D array, got ndim={X.ndim}")

        if y.ndim != 1:
            raise ValueError(f"y must have be a 1D array, got ndim={y.ndim}")

        if X.shape[0] != y.shape[0]:
            raise ValueError(f"X and y must have the same number of rows, got {X.shape[0]} and {y.shape[0]}.")

        n, d = X.shape
        X_design = np.column_stack((np.ones(n), X))

        #least squared solution
        XtX = X_design.T @ X_design
        XtX_inv = np.linalg.inv(XtX)
        Xty = X_design.T @ y
        beta = XtX_inv @ Xty

        self._beta = beta
        self._X = X_design
        self._XtX_inv = XtX_inv
        self._y = y
        self._n = n
        self._d = d

    def predict(self, X):
        _X = np.array(X)

        if _X.ndim == 1:
            _X = _X.reshape(-1, 1)

        if X.shape[1] == self.d:
            _X = np.column_stack((np.ones(_X.shape[0]), _X))
        return X @ self._beta

    @property
    def d(self):
        return self._d

    @property
    def n(self):
        return self._n

    @property
    def df(self):
        return self._n - (self._d + 1)

    @property
    def beta(self):
        return self._beta

    @property
    def variance(self):
        return self.sse / self.df

    @property
    def covariance_matrix(self):
        return self.variance * self._XtX_inv

    @property
    def std(self):
        return float(np.sqrt(self.variance))

    @property
    def significance(self):
        return 0.0

    @property
    def r2(self):
        return float(self.ssr / self.syy)

    @property
    def residuals(self):
        return self._y - self.predict(self._X)

    @property
    def sse(self):
        return float(np.sum(np.square(self.residuals)))

    @property
    def rmse(self):
        return float(np.sqrt(self.sse / self.n))

    @property
    def relevance(self):
        return float(self.ssr / self.syy)

    @property
    def syy(self):
        return float(np.sum(np.square(self._y - np.mean(self._y))))

    @property
    def ssr(self):
        return float(self.syy - self.sse)

    @property
    def f_statistic(self):
        return float((self.ssr / self.d) / self.variance)

    @property
    def f_p_value(self):
        f = self.f_statistic()
        p = stats.f.sf(f,self.d, self.df)
        return float(p)

if __name__ == "__main__":
    print("Linear Regression")