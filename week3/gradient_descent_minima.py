from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def f(x, y):
    return x + 3 * y


# def grad_f (x, y):

x = np.linspace(-5, 5, 100)
y = np.linspace(-5, 5, 100)

x0, y0 = 4, -2

X, Y = np.meshgrid(x, y)
Z = f(X, Y)

fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")
ax.plot_surface(X, Y, Z, cmap="viridis")
ax.scatter(x0, y0, f(x0, y0), color="red", s=60, label="(x0, y0)")
ax.legend()
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("f(x, y)")

# Gradient field: (df/dx, df/dy) = (1, 3)
U = np.ones_like(X)
V = 3 * np.ones_like(Y)

fig2, ax2 = plt.subplots()
ax2.contourf(X, Y, Z, levels=20, cmap="viridis")
ax2.quiver(X[::10, ::10], Y[::10, ::10], U[::10, ::10], V[::10, ::10], color="white")
ax2.scatter(x0, y0, color="red")
ax2.set_xlabel("x")
ax2.set_ylabel("y")
ax2.set_title("Gradient field of f(x, y)")

plt.show()
