# rk_compare.py
import math
import numpy as np
import matplotlib.pyplot as plt

def f(x,y): return y - x*x + 1
def exact(x): return (x+1)**2 - 0.5*np.exp(x)

def rk2_heun(f,x0,y0,h,n):
    xs=[x0]
    ys=[y0]
    x,y=x0,y0
    for i in range(n):
        k1 = f(x,y)
        y_pred = y + h*k1
        k2 = f(x+h, y_pred)
        y = y + h*(k1+k2)/2
        x = x + h
        xs.append(x); ys.append(y)
    return np.array(xs), np.array(ys)

def rk4(f,x0,y0,h,n):
    xs=[x0]; ys=[y0]
    x,y=x0,y0
    for i in range(n):
        k1 = f(x,y)
        k2 = f(x+h/2, y + h*k1/2)
        k3 = f(x+h/2, y + h*k2/2)
        k4 = f(x+h, y + h*k3)
        y = y + h*(k1 + 2*k2 + 2*k3 + k4)/6
        x = x + h
        xs.append(x); ys.append(y)
    return np.array(xs), np.array(ys)

h = 0.2
n = int(1.0/h)
x0,y0 = 0.0,0.5

xs_ex = np.linspace(0,1,101)
ys_ex = exact(xs_ex)

xs2, ys2 = rk2_heun(f, x0, y0, h, n)
xs4, ys4 = rk4(f, x0, y0, h, n)

plt.figure(figsize=(8,5))
plt.plot(xs_ex, ys_ex, label='Eksak')
plt.plot(xs2, ys2, 'o--', label='RK2 (Heun)')
plt.plot(xs4, ys4, 's--', label='RK4')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.grid(True)
plt.title('hasil perbandingan Heun, RK-4, dan Solusi Eksak')
plt.savefig('rk_comparison.png', dpi=300)
plt.show()
