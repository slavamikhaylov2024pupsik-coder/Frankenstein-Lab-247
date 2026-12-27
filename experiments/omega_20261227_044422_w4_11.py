import numpy as np
from scipy.integrate import solve_ivp

def FitzHughNagumo(t, y, a=0.7, b=0.8, c=0.08):
    V, W = y
    dVdt = V - (V**3) / 3.0 - W + 0.5
    dWdt = c * (V + a - b * W)
    return [dVdt, dWdt]

t_span = (0, 50)
t_eval = np.linspace(0, 50, 10)
y0 = [-1.0, 1.0]

sol = solve_ivp(FitzHughNagumo, t_span, y0, t_eval=t_eval)

print(f"{'Time':<10} | {'Voltage (V)':<12} | {'Recovery (W)':<12}")
print("-" * 40)
for t, v, w in zip(sol.t, sol.y[0], sol.y[1]):
    print(f"{t:<10.2f} | {v:<12.4f} | {w:<12.4f}")