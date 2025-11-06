import cvxpy as cp


class Ridge:
    def __init__(self) -> None:
        pass

    def loss_fn(self, A, b, x):
        return cp.pnorm(b - A @ x, p=2) ** 2

    def regularizer(self, x):
        return cp.pnorm(x, p=2) ** 2

    def objective_fn(self, A, b, x, lambd):
        return self.loss_fn(A, b, x) + lambd * self.regularizer(x)

    def mse(self, A, b, x):
        return (1.0 / A.shape[0]) * self.loss_fn(A, b, x).value

    def getTypeName(self):
        return "Ridge Regression"


class Lasso:
    def __init__(self) -> None:
        pass

    def loss_fn(self, A, b, x):
        return cp.pnorm(b - A @ x, p=1) ** 2

    def regularizer(self, x):
        return cp.pnorm(x, p=2) ** 2

    def objective_fn(self, A, b, x, lambd):
        return self.loss_fn(A, b, x) + lambd * self.regularizer(x)

    def mse(self, A, b, x):
        return (1.0 / A.shape[0]) * self.loss_fn(A, b, x).value

    def getTypeName(self):
        return "Lasso Regression"
