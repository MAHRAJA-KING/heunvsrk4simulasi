import numpy as np
import matplotlib.pyplot as plt
import math

# Persamaan diferensial
def f(x, y):
    return y - x**2 + 1

# Solusi eksak
def exact(x):
    return (x + 1)**2 - 0.5 * np.exp(x)

# Metode Heun (RK2)
def heun(f, x0, y0, h, n):
    x = np.zeros(n+1)
    y = np.zeros(n+1)
    x[0], y[0] = x0, y0
    for i in range(n):
        k1 = f(x[i], y[i])
        k2 = f(x[i]+h, y[i]+h*k1)
        y[i+1] = y[i] + (h/2)*(k1 + k2)
        x[i+1] = x[i] + h
    return x, y

# Metode RK4
def rk4(f, x0, y0, h, n):
    x = np.zeros(n+1)
    y = np.zeros(n+1)
    x[0], y[0] = x0, y0
    for i in range(n):
        k1 = f(x[i], y[i])
        k2 = f(x[i]+h/2, y[i]+h*k1/2)
        k3 = f(x[i]+h/2, y[i]+h*k2/2)
        k4 = f(x[i]+h, y[i]+h*k3)
        y[i+1] = y[i] + (h/6)*(k1 + 2*k2 + 2*k3 + k4)
        x[i+1] = x[i] + h
    return x, y

# Parameter
x0, y0 = 0, 0.5
h = 0.2
x_exact = np.arange(0, 1.01, 0.01)
y_exact = exact(x_exact)
n = int(1/h)

# Hitung Heun dan RK4
xh, yh = heun(f, x0, y0, h, n)
xr, yr = rk4(f, x0, y0, h, n)

# Error
y_exact_points = exact(xh)
error_heun = np.abs(y_exact_points - yh)
error_rk4 = np.abs(y_exact_points - yr)
# Buat tabel gabungan
data = []
for i in range(len(x_heun)):
    data.append([
        f"{x_heun[i]:.1f}",
        f"{y_heun[i]:.6f}",
        f"{y_rk4[i]:.6f}",
        f"{y_exact[i]:.6f}",
        f"{error_heun[i]:.6e}",
        f"{error_rk4[i]:.6e}"
    ])

headers = ["x", "Heun", "RK4", "Eksak", "Error Heun", "Error RK4"]

print("\n=== Hasil Perbandingan Metode Heun dan RK4 ===\n")
print(tabulate(data, headers=headers, tablefmt="grid"))
 

# Tampilkan tabel hasil
print("x\tHeun\tRK4\tEksak\tError Heun\tError RK4")
for i in range(len(xh)):
    print(f"{xh[i]:.1f}\t{yh[i]:.6f}\t{yr[i]:.6f}\t{y_exact_points[i]:.6f}\t{error_heun[i]:.6e}\t{error_rk4[i]:.6e}")

from tabulate import tabulate

# Plot hasil
plt.figure(figsize=(8,5))
plt.plot(x_exact, y_exact, label='Solusi Eksak', linewidth=2)
plt.plot(xh, yh, label='Heun (RK2)')
plt.plot(xr, yr, label='Runge-Kutta 4')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Hasil Perbandingan Metode Heun dan RK4')
plt.legend()
plt.grid(True)
plt.show()
