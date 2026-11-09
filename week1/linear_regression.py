import numpy as np
import pandas as pd
import scipy.linalg as sla
import matplotlib.pyplot as plt

from sklearn import datasets
from sklearn.linear_model import LinearRegression, Lasso, Ridge


class MyLinearRegression:

    def __init__(self) -> None:
        self.w: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        assert len(y.shape) == 1 and len(X.shape) == 2
        assert X.shape[0] == y.shape[0]

        y = y[:, np.newaxis]
        l, n = X.shape

        # hstack объединяет уже созданные массивы по столбцам; array преобразует данные в ndarray.
        X_train = self.get_X_train(X, l)
        self.w = np.linalg.inv(X_train.T @ X_train) @ X_train.T @ y
        return self

    def predict(self, X: np.ndarray):
        l, n = X.shape
        assert self.w is not None
        X_train = self.get_X_train(X, l)
        y_pred = X_train @ self.w
        return y_pred

    def get_X_train(self, X: np.ndarray, l: int):
        X_train = np.hstack((X, np.ones((l, 1))))  # TODO
        return X_train

    def get_weights(self):
        assert self.w is not None
        return self.w.copy()


from sklearn.model_selection import train_test_split

a, b = 5, 6


def linear_expression(x: np.ndarray):
    return a * x + b


objects_amount = 50
x_range = 5

X = np.linspace(-x_range, x_range, objects_amount)
y = linear_expression(X) + np.random.randn(objects_amount) * x_range

# выделим половину объектов на тест
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.9)

# plt.figure(figsize=(10, 6))
# plt.plot(X, linear_expression(X), label='real', c='g')
# plt.scatter(X_train, y_train, label='train', c='b')
# plt.scatter(X_test, y_test, label='test', c='orange')

# plt.title("Generated dataset")
# plt.grid(alpha=0.2)
# plt.legend()
# plt.show()

regressor = MyLinearRegression()
regressor.fit(X=np.array(X[:, np.newaxis]), y=np.array(y))
predictions = regressor.predict(np.array(X[:, np.newaxis]))
w = regressor.get_weights()
print('weights', w)

plt.figure(figsize=(10, 6))
plt.plot(X, linear_expression(X), label='real', c='g')
plt.scatter(X, y, label='train', c='b')
plt.plot(X, predictions, label='prediction', c='r')
# plt.scatter(X_test, y_test, label='test', c='orange')

plt.title("Generated dataset")
plt.grid(alpha=0.2)
plt.legend()
plt.show()
