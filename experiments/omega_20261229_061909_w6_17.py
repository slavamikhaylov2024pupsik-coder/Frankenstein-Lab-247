import numpy as np
from scipy.integrate import ode

def f(t, y):
    return [y[1], -np.sin(y[0])]

r = ode(f).set_integrator('vode', method='bdf')
r.set_initial_value([3.14, 0], 0)

print(f"{'Step':<10}{'Time':<10}{'Angle':<10}")
for i in range(1, 6):
    r.integrate(i * 0.1)
    print(f"{i:<10}{r.t:<10.4f}{r.y[0]:<10.4f}")