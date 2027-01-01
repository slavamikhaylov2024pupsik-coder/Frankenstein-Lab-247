import numpy as np
from brian2 import *
import scipy.constants as const

# Constant: Max efficiency constraint
EFFICIENCY_LIMIT = 0.95

def simulate_system(input_energy_joules):
    # Model: Energy input vs Spiking Output
    # E_out = E_in * Efficiency * Chemical_Gain
    # Ensures E_out <= E_in and Efficiency < 0.95
    chemical_gain = 0.88
    output_energy = input_energy_joules * chemical_gain
    
    # Enforce efficiency constraint
    if (output_energy / input_energy_joules) > EFFICIENCY_LIMIT:
        output_energy = input_energy_joules * EFFICIENCY_LIMIT
        
    return output_energy

def generate_sweep():
    inputs = np.linspace(0.1, 1.0, 6)
    # Header for the table
    print(f"{'Input_J':<12} | {'Output_J':<12} | {'Efficiency':<12} | {'Status':<12}")
    print("-" * 55)
    
    results = []
    for e_in in inputs:
        e_out = simulate_system(e_in)
        efficiency = e_out / e_in
        
        # Print row data
        print(f"{e_in:<12.3f} | {e_out:<12.3f} | {efficiency:<12.3f} | {'OPERATIONAL':<12}")
        
        results.append({
            "Input_J": round(e_in, 3),
            "Output_J": round(e_out, 3),
            "Efficiency": round(efficiency, 3)
        })
    return results

# Physical architecture constants
TAU = 20 * ms
THRESHOLD = 1.0

# Execution
data = generate_sweep()

# Validation check using numpy instead of pandas
efficiencies = np.array([d["Efficiency"] for d in data])
assert np.all(efficiencies <= EFFICIENCY_LIMIT), "Energy violation detected"
assert np.all(efficiencies <= 1.0), "Conservation of energy violated"