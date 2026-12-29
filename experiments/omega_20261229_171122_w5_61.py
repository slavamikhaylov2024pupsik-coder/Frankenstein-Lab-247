import numpy as np
import scipy.optimize
import networkx

# Constants for the Entropic Oscillator
efficiency_limit = 0.95
entropy_factor = 0.02  # Degradation rate constant

def calculate_oscillation(input_energy, degradation_rate):
    # Physics: E_out = (E_in - degradation) * efficiency
    # E_in - degradation must be > 0 (Energy conservation)
    degradation = input_energy * degradation_rate
    if degradation >= input_energy:
        return 0.0
    
    net_energy = input_energy - degradation
    output_energy = net_energy * 0.85 # Fixed system efficiency < 95%
    return output_energy

def run_simulation():
    inputs = np.linspace(10, 100, 6)
    
    # Header
    print(f"{'Input_Energy':<15}{'Degradation_Loss':<18}{'Output_Energy':<15}{'Stability_Index':<18}{'Efficiency':<12}{'State':<12}")
    print("-" * 90)
    
    for e_in in inputs:
        e_out = calculate_oscillation(e_in, entropy_factor)
        stability = (e_out / e_in) if e_in > 0 else 0
        deg_loss = round(e_in * entropy_factor, 2)
        out_en = round(e_out, 2)
        stab_idx = round(stability, 4)
        eff = round(e_out / e_in, 3)
        state = "Active" if stability > 0.7 else "Degrading"
        
        print(f"{round(e_in, 2):<15.2f}{deg_loss:<18.2f}{out_en:<15.2f}{stab_idx:<18.4f}{eff:<12.3f}{state:<12}")

if __name__ == "__main__":
    run_simulation()