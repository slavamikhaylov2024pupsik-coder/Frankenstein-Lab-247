import numpy as np
from brian2 import *
import scipy.stats as stats

# Chemical structure: Ferrocene-derivative backbone
# SMILES: [Fe](C1=CC=CC=C1)(C2=CC=CC=C2)CC(N)C(=O)O
smiles_core = "[Fe](C1=CC=CC=C1)(C2=CC=CC=C2)CC(N)C(=O)O"

def simulate_ncp_dynamics():
    """
    Simulates neural spiking dynamics under energy constraints.
    E_out = V_in * efficiency (where efficiency < 0.95)
    """
    n_steps = 6
    voltage_in = np.linspace(0.5, 5.0, n_steps)
    efficiency = 0.92
    
    # Data storage using list of lists to avoid pandas dependency
    data = []
    header = ["Voltage_IN", "Power_Out", "Efficiency", "Stability_Idx", "Spike_Hz", "Entropy_Waste"]
    
    for v_in in voltage_in:
        e_out = v_in * efficiency
        # Chemical stability factor based on iron-core complex decay
        stability = 1 - (np.exp(-0.1 * v_in))
        
        # Calculate spike frequency (Hz)
        spike_rate = (v_in * 20) * stability
        entropy_waste = v_in - e_out
        
        data.append([
            round(v_in, 3), 
            round(e_out, 3), 
            efficiency, 
            round(stability, 3), 
            round(spike_rate, 3), 
            round(entropy_waste, 3)
        ])
        
    return header, data

def print_table(header, data):
    # Print header
    print(f"{header[0]:<12} | {header[1]:<10} | {header[2]:<10} | {header[3]:<12} | {header[4]:<10} | {header[5]:<12}")
    print("-" * 85)
    # Print rows
    for row in data:
        print(f"{row[0]:<12.3f} | {row[1]:<10.3f} | {row[2]:<10.3f} | {row[3]:<12.3f} | {row[4]:<10.3f} | {row[5]:<12.3f}")

def validate_physics(data):
    for row in data:
        v_in, e_out, eff, _, _, _ = row
        if e_out > v_in:
            raise ValueError("Energy conservation violation: E_out > E_in")
        if eff >= 0.95:
            raise ValueError("Efficiency threshold exceeded: >= 0.95")

# Execution
header, results = simulate_ncp_dynamics()
validate_physics(results)
print_table(header, results)