import numpy as np
from scipy.integrate import solve_ivp

def system_ode(t, y):
    dydt = [-0.5 * y[0], -0.2 * y[1], -0.1 * y[2]]
    return dydt

t_span = (0, 10)
t_eval = np.linspace(0, 10, 5)
y0 = [10.0, 20.0, 30.0]

sol = solve_ivp(system_ode, t_span, y0, t_eval=t_eval)

print(f"{'Time':<10} | {'Var 1':<10} | {'Var 2':<10} | {'Var 3':<10}")
print("-" * 46)
for i in range(len(sol.t)):
    print(f"{sol.t[i]:<10.2f} | {sol.y[0][i]:<10.2f} | {sol.y[1][i]:<10.2f} | {sol.y[2][i]:<10.2f}")