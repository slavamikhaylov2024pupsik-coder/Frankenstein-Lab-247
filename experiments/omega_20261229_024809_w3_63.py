import numpy as np
from scipy.integrate import odeint

def model(y, t):
    return -2.0 * y

t = np.linspace(0, 4, 5)
y0 = [1.0]
sol = odeint(model, y0, t)

print("Time\tState")
for ti, yi in zip(t, sol):
    print(f"{ti:.1f}\t{yi[0]:.4f}")