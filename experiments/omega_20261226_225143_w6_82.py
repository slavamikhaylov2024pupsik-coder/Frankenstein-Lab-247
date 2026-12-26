import numpy as np
from scipy.integrate import odeint
import networkx as nx

def polymer_hydrogel_dynamics(y, t, omega, amplitude):
    x, v, V = y
    
    k_spring = 2.5      
    gamma = 0.8         
    alpha = 1.2         
    beta = 0.1          
    C_cap = 0.5         
    R_load = 10.0       
    
    F_ext = amplitude * np.sin(omega * t)
    
    dxdt = v
    dvdt = (F_ext - k_spring * x - gamma * v - beta * v**3 - alpha * V) / 1.0
    dVdt = (alpha * v - V / (R_load * C_cap)) / C_cap
    
    return [dxdt, dvdt, dVdt]

t = np.linspace(0, 10, 100)
y0 = [0.1, 0.0, 0.0]
sol = odeint(polymer_hydrogel_dynamics, y0, t, args=(1.0, 0.5))

print(f"{'Time':<10} | {'Displacement':<15} | {'Voltage':<10}")
print("-" * 40)
for i in range(0, 100, 20):
    print(f"{t[i]:<10.2f} | {sol[i, 0]:<15.4f} | {sol[i, 2]:<10.4f}")