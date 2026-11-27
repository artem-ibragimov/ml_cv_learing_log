import torch
import pprint

zeros = torch.zeros(2, 3)
x_tensor = torch.tensor([[1, 2], [3, 4]])
y_tensor = torch.tensor([[-10, 3], [5, -4]])

# print(x_tensor + y_tensor)
# print(x_tensor * y_tensor)
# print(x_tensor @ y_tensor)

import torch.nn as nn

in_features = 5
out_features = 3
linear_layer = nn.Linear(in_features, out_features, bias=True)

# print(linear_layer.weight)

activation = nn.Tanh()
# print(activation(x_tensor))

random_tensor = torch.rand(5)
input = linear_layer(random_tensor)
output = activation(input)
# print(random_tensor, input, output)

import numpy as np
from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt

# генерируем 1200 точек, распределенных вокруг двух центров: (-2,0.5) и (3,-0.5)
X, y = make_blobs(n_samples=1200, centers=[[-2, 0.5], [3, -0.5]], cluster_std=1, random_state=42)

# отрисовываем точки на плоскости, покрасив их в два цвета в зависимости от класса
# colors = ("red", "green")
# colored_y = np.zeros(y.size, dtype=str)

# for i, cl in enumerate([0, 1]):
#     colored_y[y.ravel() == cl] = str(colors[i])

# plt.figure(figsize=(10, 7))
# plt.scatter(X[:, 0], X[:, 1], c=colored_y)
# plt.show()

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=200)


#
class Net(nn.Module):

    def __init__(self):
        super(Net, self).__init__()

        self.fc1 = nn.Linear(2, 2)
        self.act1 = nn.Sigmoid()  # можно заменить на nn.Tanh / nn.ReLU / ...

        self.fc2 = nn.Linear(2, 1)
        self.act2 = nn.Sigmoid()

    def forward(self, x: torch.FloatTensor):
        """
        params:
            x (torch.Tensor): данные, поданные на вход сети
        """

        x = self.fc1(x)
        x = self.act1(x)

        x = self.fc2(x)
        x = self.act2(x)
        return x


model = Net()

nn_prediction = model.forward(torch.FloatTensor(X_test))

X = torch.randn((3, 2))
y = torch.FloatTensor([[0], [1], [0]])
criterion = torch.nn.BCELoss()

print("X", X)
net = Net()
optimizer = torch.optim.SGD(net.parameters(), lr=1e-3)

print("net.fc1.weight", net.fc1.weight)
print("net.fc1.bias", net.fc1.bias)
y_pred = net(X)
loss = criterion(y_pred, y)
loss.backward()
optimizer.step()
optimizer.zero_grad()

print("loss.backward")
print("net.fc1.weight", net.fc1.weight)
print("net.fc1.bias", net.fc1.bias)
