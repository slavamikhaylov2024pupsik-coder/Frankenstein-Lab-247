import numpy as np
from scipy.integrate import ode

def calc_ode(t, y):
    return [-0.5 * y[0], -0.2 * y[1]]

r = ode(calc_ode).set_integrator('vode', method='bdf')
r.set_initial_value([1.0, 2.0], 0)

data = []
while r.successful() and r.t < 5:
    r.integrate(r.t + 1)
    data.append([r.t, r.y[0], r.y[1]])

arr = np.array(data)
print("Time\tVar1\tVar2")
for row in arr:
    print(f"{row[0]:.1f}\t{row[1]:.4f}\t{row[2]:.4f}")