import numpy as np
from scipy.integrate import odeint

def cycle_dynamics(y, t):
    S, E, I, R = y
    beta = 0.3
    sigma = 0.1
    gamma = 0.05
    N = 1000.0
    
    dSdt = -beta * S * I / N
    dEdt = beta * S * I / N - sigma * E
    dIdt = sigma * E - gamma * I
    dRdt = gamma * I
    
    return [dSdt, dEdt, dIdt, dRdt]

t = np.linspace(0, 100, 10)
y0 = [999.0, 1.0, 0.0, 0.0]
solution = odeint(cycle_dynamics, y0, t)

print("Time\tSusceptible\tExposed\tInfectious\tRecovered")
print("-" * 55)
for i in range(len(t)):
    print(f"{t[i]:.1f}\t{solution[i,0]:.1f}\t\t{solution[i,1]:.1f}\t{solution[i,2]:.1f}\t\t{solution[i,3]:.1f}")