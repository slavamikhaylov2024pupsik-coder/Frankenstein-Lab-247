import numpy as np
from scipy.integrate import odeint

def system_ode(y, t):
    A, B, C, D, E = y
    dA = -0.5 * A + B
    dB = 0.5 * A - 1.0 * B + C
    dC = B - 1.5 * C + D
    dD = C - 2.0 * D + E
    dE = D - 2.5 * E
    return [dA, dB, dC, dD, dE]

t = np.linspace(0, 10, 10)
y0 = [10.0, 5.0, 2.0, 1.0, 0.5]
sol = odeint(system_ode, y0, t)

print("Time |   A   |   B   |   C   |   D   |   E   ")
print("-" * 45)
for i in range(len(t)):
    print(f"{t[i]:4.1f} | {sol[i,0]:5.2f} | {sol[i,1]:5.2f} | {sol[i,2]:5.2f} | {sol[i,3]:5.2f} | {sol[i,4]:5.2f}")