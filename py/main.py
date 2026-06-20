import cupy as cp
import matplotlib.pyplot as plt

dx = 0.01
dy = 0.01

nx = 400
ny = 400

x = cp.arange(0, nx*dx, dx)
y = cp.arange(0, ny*dy, dy)
X, Y = cp.meshgrid(x, y)

plt.figure(figsize=(6, 6))
plt.scatter(cp.asnumpy(X), cp.asnumpy(Y), s=1)
plt.xlabel('x')
plt.ylabel('y')
plt.title('Grid Plot')
plt.show()
