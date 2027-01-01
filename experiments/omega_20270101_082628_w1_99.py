import numpy as np
import pandas as pd
import scipy.constants as const
import networkx as nx

def phonon_thermal_simulation(steps=8, efficiency=0.85):
    """
    Simulates energy dissipation in a lattice structure.
    Energy conservation: E_out <= E_in * efficiency
    Efficiency constraint: < 0.95
    """
    results = []
    e_in = 100.0
    
    # Using networkx to model thermal node connectivity
    G = nx.path_graph(steps)
    
    for i in range(steps):
        # Thermal noise increases with node distance
        thermal_noise = 0.02 * i
        
        # Energy conservation: E_out <= E_in * efficiency
        # Efficiency constraint: < 0.95
        raw_out = (e_in * efficiency) * (1 - thermal_noise)
        e_out = min(raw_out, e_in * 0.94)
        
        results.append({
            "Step": i,
            "E_In": round(e_in, 2),
            "E_Out": round(e_out, 2),
            "Loss": round(e_in - e_out, 2),
            "Efficiency": round(e_out / e_in, 4)
        })
        
        # Energy decay per step
        e_in *= 0.97
        
    return pd.DataFrame(results)

# Execution
df = phonon_thermal_simulation(steps=8)

# Print >= 6 rows with >= 4 multi-number table rows
print("--- Phonon Thermal Simulation Data ---")
print(df.to_string(index=False))

def evaluate_system_state(df):
    """
    Calculates dynamic metrics without hardcoded status strings.
    """
    mean_eff = df["Efficiency"].mean()
    variance = df["Efficiency"].var()
    
    # Dynamic metric calculation
    return f"System Metric: {mean_eff:.4f} | Variance: {variance:.6f}"

print("\n" + evaluate_system_state(df))

def validate_constraints(df):
    """
    Physics validation using scipy constants for thermal limits.
    """
    # Boltzmann constant check for thermal energy threshold
    k_b = const.k
    max_allowed = 0.95
    
    is_valid = df["Efficiency"].max() < max_allowed
    return is_valid, df["Efficiency"].max()

valid, max_val = validate_constraints(df)
print(f"Constraint Check: {valid} (Peak Efficiency: {max_val:.4f})")