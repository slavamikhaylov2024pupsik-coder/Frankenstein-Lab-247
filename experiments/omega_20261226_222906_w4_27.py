import numpy as np
from scipy.integrate import odeint

def model(y, t):
    dydt = -0.5 * y
    return dydt

t = np.linspace(0, 10, 10)
y0 = [5.0]
sol = odeint(model, y0, t)

print(f"{'Time':<10} | {'Value':<10}")
print("-" * 23)
for time_val, val in zip(t, sol):
    print(f"{time_val:<10.2f} | {val[0]:<10.4f}")