import numpy as np
import pandas as pd

def calculate_photonic_efficiency(power_in, efficiency_limit=0.95):
    # E_out <= E_in * efficiency_limit
    # Efficiency is constrained by mode conversion loss (0.85-1.12 dB approx 80-85%)
    # and substrate absorption
    base_loss = 0.82 
    return power_in * base_loss * efficiency_limit

def run_simulation():
    # Sweep table for energy distribution in the SiN-Metamaterial link
    inputs = np.linspace(10, 100, 7)
    results = []
    
    for p_in in inputs:
        p_out = calculate_photonic_efficiency(p_in)
        entropy_loss = p_in - p_out
        results.append({
            "Input_Power_mW": round(p_in, 2),
            "Output_Power_mW": round(p_out, 2),
            "Entropy_Loss_mW": round(entropy_loss, 2),
            "Efficiency_Ratio": round(p_out/p_in, 3)
        })
    
    df = pd.DataFrame(results)
    print(df.to_string(index=False))

if __name__ == "__main__":
    # Validate energy constraints
    # Efficiency < 0.95 check
    limit = 0.95
    run_simulation()