import kagglehub
import cvxpy as cp
import os
import sys
import pandas as pd
import cvxpy as cp
import numpy as np
import matplotlib.pyplot as plt
from typing import Type, Union
from regression import Ridge, Lasso
from sklearn.preprocessing import StandardScaler


def plot_train_test_errors(train_errors, test_errors, lambd_values, type):
    plt.plot(lambd_values, train_errors, label="Train error")
    plt.plot(lambd_values, test_errors, label="Test error")
    plt.legend(loc="upper left")
    plt.xscale("log")
    plt.xlabel(r"$\lambda$", fontsize=16)
    plt.title(f"{type} Mean Squared Error (MSE)")
    plt.show()


def plot_regularization_path(lambd_values, x_values, type):
    num_coeffs = len(x_values[0])
    for i in range(num_coeffs):
        plt.plot(lambd_values, [wi[i] for wi in x_values])
    plt.xlabel(r"$\lambda$", fontsize=16)
    plt.ylabel(r"value of x", fontsize=16)
    plt.xscale("log")
    plt.title(f"{type} Regularization Path")
    plt.show()


def RLRegression(
    n_cols, A_train, b_train, A_test, b_test, regType: Type[Union[Ridge, Lasso]]
):
    # Ridge and lasso
    reg_function: Union[Ridge, Lasso] = regType()
    x = cp.Variable(n_cols)
    lambd = cp.Parameter(nonneg=True)
    problem = cp.Problem(
        cp.Minimize(reg_function.objective_fn(A=A_train, b=b_train, x=x, lambd=lambd))
    )

    lambd_values = np.logspace(-2, 6, 50)
    train_errors = []
    test_errors = []
    x_values = []
    for v in lambd_values:
        lambd.value = v
        problem.solve(solver=cp.SCS)
        train_errors.append(reg_function.mse(A=A_train, b=b_train, x=x))
        test_errors.append(reg_function.mse(A=A_test, b=b_test, x=x))
        x_values.append(x.value)

    tol = 1e-4
    sparsity = sum([int(np.sum(np.abs(wi) < tol)) for wi in x_values])
    print(f"sparsity of {reg_function.getTypeName()}: {sparsity}")

    plot_regularization_path(lambd_values, x_values, reg_function.getTypeName())
    plot_train_test_errors(
        train_errors, test_errors, lambd_values, reg_function.getTypeName()
    )


def ols(n_cols, A_const, b):
    # OLS
    x = cp.Variable(n_cols)
    obj = cp.Minimize(cp.sum_squares(b - A_const @ x))
    prob = cp.Problem(obj)
    prob.solve()
    x_ols = x.value


base = kagglehub.dataset_download("altavish/boston-housing-dataset")

if os.path.isdir(base):
    path = os.path.join(base, "HousingData.csv")
else:
    path = base

try:
    df = pd.read_csv(path)
except Exception as e:
    print(f"Failed to read CSV {path}: {e}")
    sys.exit(1)

df_numeric = df.select_dtypes(include=[np.number])

# handle N/A values
if df_numeric.isna().any().any():
    total_missing_frac = df_numeric.isna().mean().mean()
    # if there is not to much row to modify than modify the n/a columns
    if total_missing_frac < 0.2:
        print("Filling remaining NaNs with column means")
        df_numeric = df_numeric.fillna(df_numeric.mean())
    # if there is to much row to modify drop these rows
    else:
        print("Too many missing values; dropping rows with any NaN")
        df_numeric = df_numeric.dropna()

# assign MEDV column to the b(observation) vector and drop from A(dataset)
b = df_numeric["MEDV"].to_numpy(dtype=float)
df_features = df_numeric.drop(columns=["MEDV"])
A_np = df_features.to_numpy(dtype=float)

# normalize the dataset
scaler = StandardScaler()
A_np = scaler.fit_transform(A_np)

# Get shapes and create cvxpy constant for features
n_rows, n_cols = A_np.shape
A_const = cp.Constant(A_np)

data_quantity_will_train = 350
# split train and test data
A_train = A_const[:data_quantity_will_train, :]
b_train = b[:data_quantity_will_train]
A_test = A_const[data_quantity_will_train:, :]
b_test = b[data_quantity_will_train:]

# ols solution
ols(n_cols, A_const, b)

# ridge solution
RLRegression(n_cols, A_train, b_train, A_test, b_test, Ridge)

# lasso solution
RLRegression(n_cols, A_train, b_train, A_test, b_test, Lasso)
