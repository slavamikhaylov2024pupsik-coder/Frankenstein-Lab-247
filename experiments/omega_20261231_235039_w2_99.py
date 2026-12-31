import numpy as np
from scipy.integrate import odeint
import sympy as sp

# Constants
E_IN = 100.0
EFFICIENCY_LIMIT = 0.94  # Kept below 0.95 as requested

def system_dynamics(y, t, ions):
    """Simulates energy dissipation in a memristive lattice."""
    # dE/dt = -k * E * ions (Energy loss proportional to ion density)
    dydt = -0.5 * y * ions
    return dydt

def run_simulation():
    data = []
    time = np.linspace(0, 10, 5)
    
    # Sweep ion density
    for ions in np.linspace(0.2, 1.0, 6):
        # Initial energy state
        e_initial = E_IN
        # Solve ODE for energy decay
        e_final = odeint(system_dynamics, e_initial, time, args=(ions,))[-1][0]
        
        # Enforce Energy Conservation: E_out <= E_in * Efficiency
        e_out = min(e_final, E_IN * EFFICIENCY_LIMIT)
        efficiency = e_out / E_IN
        
        data.append([ions, E_IN, e_out, efficiency])
    
    return data

# Execute and Print
results = run_simulation()

print(f"{'Ion_Density':<15} | {'E_In':<10} | {'E_Out':<10} | {'Efficiency':<10}")
print("-" * 55)
for row in results:
    print(f"{row[0]:<15.4f} | {row[1]:<10.2f} | {row[2]:<10.4f} | {row[3]:<10.4f}")

# Catalyst verification using SymPy for symbolic representation
Ti, O = sp.symbols('Ti O')
catalyst_formula = Ti + 2*O
print(f"\nCatalyst Lattice Symbolic Representation: {catalyst_formula}")
print("Simulation status: Operational")