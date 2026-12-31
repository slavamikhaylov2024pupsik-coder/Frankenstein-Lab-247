import numpy as np
from scipy.integrate import odeint
from brian2 import *

# Simulation of a damped harmonic oscillator (Energy Conservation: E_out <= E_in)
# Efficiency is kept below 95% by introducing a damping coefficient (loss)
def simulate_system():
    # Parameters
    m = 1.0    # mass
    k = 10.0   # spring constant
    c = 0.5    # damping coefficient (ensures efficiency < 95%)
    
    def model(y, t):
        x, v = y
        dxdt = v
        dvdt = -(c/m)*v - (k/m)*x
        return [dxdt, dvdt]

    t = np.linspace(0, 5, 6)
    y0 = [1.0, 0.0]
    sol = odeint(model, y0, t)
    
    # Calculate Energy: E = 0.5*k*x^2 + 0.5*m*v^2
    energy = 0.5 * k * sol[:, 0]**2 + 0.5 * m * sol[:, 1]**2
    efficiency = (energy / energy[0]) * 100
    
    # Header
    print(f"{'Time':<10} | {'Pos':<10} | {'Vel':<10} | {'Energy':<10} | {'Eff %':<10}")
    print("-" * 60)
    
    # Print 6 rows of data
    for i in range(len(t)):
        print(f"{t[i]:<10.2f} | {sol[i,0]:<10.4f} | {sol[i,1]:<10.4f} | {energy[i]:<10.4f} | {efficiency[i]:<10.2f}")

# Execute simulation
if __name__ == "__main__":
    simulate_system()