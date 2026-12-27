import numpy as np
from scipy.integrate import solve_ivp

def system(t, y):
    return [-y[0] * 0.5, y[1] * 0.1]

sol = solve_ivp(system, [0, 10], [1.0, 1.0], t_eval=np.linspace(0, 10, 5))

print("Time\tVar1\tVar2")
for t, y0, y1 in zip(sol.t, sol.y[0], sol.y[1]):
    print(f"{t:.2f}\t{y0:.4f}\t{y1:.4f}")