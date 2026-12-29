import numpy as np
import pandas as pd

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
    data = []
    inputs = np.linspace(10, 100, 6)
    for e_in in inputs:
        e_out = calculate_oscillation(e_in, entropy_factor)
        stability = (e_out / e_in) if e_in > 0 else 0
        data.append({
            "Input_Energy": round(e_in, 2),
            "Degradation_Loss": round(e_in * entropy_factor, 2),
            "Output_Energy": round(e_out, 2),
            "Stability_Index": round(stability, 4),
            "Efficiency": round(e_out / e_in, 3),
            "State": "Stable" if stability > 0.7 else "Degrading"
        })
    
    df = pd.DataFrame(data)
    print(df.to_string(index=False))

if __name__ == "__main__":
    run_simulation()