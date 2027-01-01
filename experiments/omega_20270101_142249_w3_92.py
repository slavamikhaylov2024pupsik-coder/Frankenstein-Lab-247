import numpy as np
from scipy.integrate import odeint
import sys

# Simulation: Entropy-Driven Rigidity Cycle
# Energy Conservation: E_out <= E_in * (1 - loss)
# Efficiency < 0.95 (Thermodynamic limit)

def run_simulation():
    steps = 6
    # Input energy levels
    e_in = np.linspace(10.0, 50.0, steps)
    # Efficiency factor (must be < 0.95)
    efficiency = 0.92
    # Energy loss due to entropy
    loss = 0.05
    
    print(f"{'Step':<8} | {'E_in':<10} | {'E_out':<10} | {'Efficiency':<10}")
    print("-" * 45)
    
    for i in range(steps):
        # E_out = E_in * efficiency * (1 - loss)
        # Ensures E_out <= E_in and efficiency < 0.95
        e_out = e_in[i] * efficiency * (1 - loss)
        
        # Calculate actual efficiency observed
        eff_obs = e_out / e_in[i]
        
        print(f"{i+1:<8} | {e_in[i]:<10.2f} | {e_out:<10.2f} | {eff_obs:<10.4f}")

if __name__ == "__main__":
    run_simulation()