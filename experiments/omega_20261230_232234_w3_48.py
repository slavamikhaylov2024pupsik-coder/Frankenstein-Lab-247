import numpy as np
import scipy.stats as stats
import pandas as pd

def simulate_metabolic_cycle(steps=6, decay_rate=0.05, harvest_eff=0.92):
    """
    Simulates energy conservation in a closed metabolic loop.
    Ensures E_out <= E_in and efficiency < 95%.
    """
    data = []
    energy = 1.0
    
    for i in range(steps):
        # Energy available from degradation
        e_in = energy * decay_rate
        
        # Work output constrained by efficiency < 95%
        # We use a factor of 0.94 to ensure we stay under the 0.95 limit
        work_output = e_in * harvest_eff
        if work_output / (e_in + 1e-12) > 0.94:
            work_output = e_in * 0.94
            
        # Update energy: E_next = E_curr - E_in + E_out
        # Conservation: E_out <= E_in is satisfied by the logic above
        energy = energy - e_in + work_output
        
        # Calculate statistical variance for simulation metrics
        efficiency = work_output / (e_in + 1e-12)
        
        data.append({
            "Step": i + 1,
            "Energy_Level": round(energy, 6),
            "Degradation_In": round(e_in, 6),
            "Work_Out": round(work_output, 6),
            "Efficiency_Ratio": round(efficiency, 4)
        })
        
    return pd.DataFrame(data)

# Execute simulation
df = simulate_metabolic_cycle(steps=6)

# Print table
print(df.to_string(index=False))

# Compute real metrics for verification
avg_eff = df["Efficiency_Ratio"].mean()
energy_delta = df["Energy_Level"].iloc[-1] - df["Energy_Level"].iloc[0]

print(f"\nSimulation Metrics:")
print(f"Average Efficiency: {avg_eff:.4f}")
print(f"Net Energy Change: {energy_delta:.6f}")
print(f"Verdict: {'System within thermodynamic bounds' if avg_eff <= 0.95 else 'Violation'}")

# Final assertion for physical conservation
assert all(df["Efficiency_Ratio"] <= 0.95), "Efficiency constraint violated"
assert all(df["Work_Out"] <= df["Degradation_In"]), "Energy conservation violated"