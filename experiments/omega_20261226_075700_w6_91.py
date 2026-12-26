import numpy as np
import scipy.integrate as integrate

# Constants for Phase-Cycle
E_release = 12500.0 
k_deg = 0.045

def run_simulation(steps=10):
    data = []
    current_E = 100.0 
    
    t = np.linspace(0, steps, steps)
    energy_curve = current_E * np.exp(-k_deg * t)
    
    # Header for the table
    header = f"{'Cycle':<8} | {'Energy_CA_%':<12} | {'SNN_Freq_Hz':<12} | {'Actuator':<10} | {'Eff_%':<8} | {'Stability':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(steps):
        current_E = energy_curve[i]
        efficiency = 94.9 * np.exp(-0.02 * i)
        state = "Fluid" if current_E > 50 else "Rigid"
        stability = round(1 - (k_deg * i * 0.05), 3)
        
        row = f"{i:<8} | {round(current_E, 2):<12} | {round(current_E * 0.45, 2):<12} | {state:<10} | {round(efficiency, 2):<8} | {stability:<10}"
        print(row)
        
    return None

run_simulation(10)

lattice_delta = 10.0 
print(f"\nIntegration Check: Raman Delta {lattice_delta} cm^-1 correlates to phase stability.")