import numpy as np
import pandas as pd
import scipy.stats as stats

def simulate_entropy_synapse(n_steps=10, decay_rate=0.05, efficiency=0.85):
    """
    Simulation of energy dissipation in a synaptic-like structure.
    Ensures E_out <= E_in * efficiency (Efficiency < 95%).
    """
    time = np.arange(n_steps)
    # Energy input follows a decaying potential
    e_in = 100.0 * np.exp(-0.1 * time)
    
    # Degradation increases over time, affecting structural rigidity
    degradation = 1.0 - np.exp(-decay_rate * time)
    rigidity = degradation * 0.5 
    
    # E_out constrained by efficiency factor and structural loss
    # Efficiency is kept below 0.95 as per requirements
    e_out = e_in * efficiency * (1.0 - rigidity)
    
    data = {
        "Step": time,
        "E_in": np.round(e_in, 4),
        "Degradation": np.round(degradation, 4),
        "Rigidity": np.round(rigidity, 4),
        "E_out": np.round(e_out, 4),
        "Ratio": np.round(e_out / e_in, 4)
    }
    return pd.DataFrame(data)

# Execute simulation
df_results = simulate_entropy_synapse()

# Calculate metrics for verification
mean_efficiency = df_results["Ratio"].mean()
energy_balance_check = (df_results["E_out"] <= df_results["E_in"]).all()

print("--- DYNAMIC ENTROPY SIMULATION DATA ---")
# Printing 6 rows with 4+ columns
print(df_results.head(6).to_string(index=False))

print("\n--- SYSTEM METRICS ---")
print(f"Mean Efficiency Ratio: {mean_efficiency:.4f}")
print(f"Energy Conservation Law: {'COMPLIANT' if energy_balance_check else 'VIOLATED'}")
print(f"System State: {'OPERATIONAL' if mean_efficiency < 0.95 else 'CRITICAL_OVERLOAD'}")

# Final validation check
assert mean_efficiency < 0.95, "Efficiency exceeds safety threshold"
assert energy_balance_check, "Energy conservation violation detected"