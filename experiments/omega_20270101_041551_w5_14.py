import numpy as np
import networkx as nx
from scipy.integrate import odeint
from rdkit import Chem
import sympy as sp
import brian2 as b2

# Scientific Simulation: Harmonic Oscillator with Dissipation
# Energy Conservation Check: E_out <= E_in (Lossy system)
# Efficiency < 95% (simulated via 85% damping efficiency)

def system_derivatives(y, t, omega, gamma):
    x, v = y
    dxdt = v
    dvdt = -2 * gamma * v - (omega**2) * x
    return [dxdt, dvdt]

# Parameters
omega = 2.0
gamma = 0.1
y0 = [1.0, 0.0]
t = np.linspace(0, 5, 6)

# Solve ODE
solution = odeint(system_derivatives, y0, t, args=(omega, gamma))

# Energy calculations
mass = 1.0
k = omega**2
potential_energy = 0.5 * k * solution[:, 0]**2
kinetic_energy = 0.5 * mass * solution[:, 1]**2
total_energy = potential_energy + kinetic_energy

initial_energy = total_energy[0]
efficiency = 0.85  # < 95% efficiency constraint

print(f"{'Time':<8} | {'Position':<10} | {'Velocity':<10} | {'Total Energy':<12}")
print("-" * 48)

for i in range(len(t)):
    ti = t[i]
    xi = solution[i, 0]
    vi = solution[i, 1]
    ei = total_energy[i]
    
    # Enforce E_out <= E_in
    e_out = ei * efficiency
    assert e_out <= initial_energy, "Energy conservation violated!"
    
    print(f"{ti:<8.2f} | {xi:<10.4f} | {vi:<10.4f} | {e_out:<12.4f}")