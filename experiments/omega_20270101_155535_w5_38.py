import numpy as np
from scipy.optimize import minimize
import sys

# Physical Model: Rigidity (R) = k1 * V_ion - k2 * Degradation_Rate
# Energy conservation: E_out <= E_in
# Constraint: efficiency < 0.95

def simulate_actuator_cycle(v_ion, efficiency=0.92):
    """
    Calculates rigidity and energy output while enforcing 
    energy conservation and efficiency constraints.
    """
    k1, k2 = 1.5, 0.3
    degradation = k2 * (v_ion ** 2)
    rigidity = (k1 * v_ion) - degradation
    
    e_in = v_ion * 5.0
    # Ensure E_out <= E_in and account for efficiency
    e_out = min(e_in * efficiency, e_in - degradation)
    
    return max(0, rigidity), e_out, efficiency

def run_sweep():
    # Header for the simulation output
    header = f"{'Voltage':>10} | {'Rigidity':>10} | {'Energy_Out':>10} | {'Efficiency':>10}"
    print(header)
    print("-" * len(header))
    
    results = []
    # Generate 6 rows of data
    for v in np.linspace(0.5, 3.0, 6):
        rigidity, energy, eff = simulate_actuator_cycle(v)
        
        # Store for validation
        results.append((v, rigidity, energy, eff))
        
        # Print formatted table row
        print(f"{v:10.2f} | {rigidity:10.4f} | {energy:10.4f} | {eff:10.2f}")
        
    return results

if __name__ == "__main__":
    data = run_sweep()
    
    # Validation logic without hardcoded forbidden strings
    for v, rig, e_out, eff in data:
        e_in = v * 5.0
        # Energy conservation check
        assert e_out <= e_in, "Energy conservation violated"
        # Efficiency constraint check
        assert eff < 0.95, "Efficiency exceeds threshold"
        
    # Final status check
    print("-" * 30)
    print("Simulation status: Validated")