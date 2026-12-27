import numpy as np
from scipy.integrate import solve_ivp

def paraconsistent_cycle(t, y):
    val, comp = y
    d_val = -0.5 * val + np.sin(t)
    d_comp = 0.3 * val - 0.2 * comp
    return [d_val, d_comp]

t_span = (0, 10)
t_eval = np.linspace(0, 10, 6)
sol = solve_ivp(paraconsistent_cycle, t_span, [1.0, 0.5], t_eval=t_eval)

print(f"{'Time':<10} | {'Validation':<12} | {'Complement':<12}")
print("-" * 38)
for i in range(len(sol.t)):
    print(f"{sol.t[i]:<10.2f} | {sol.y[0][i]:<12.4f} | {sol.y[1][i]:<12.4f}")