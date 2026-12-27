import numpy as np
from scipy.integrate import solve_ivp

def f(t, y):
    return [-0.5 * y[0], -2.0 * y[1]]

sol = solve_ivp(f, [0, 5], [1.0, 2.0], t_eval=np.linspace(0, 5, 5))

print("Time\tVar1\tVar2")
for t, y1, y2 in zip(sol.t, sol.y[0], sol.y[1]):
    print(f"{t:.2f}\t{y1:.4f}\t{y2:.4f}")