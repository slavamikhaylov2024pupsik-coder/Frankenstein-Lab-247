import numpy as np
import pandas as pd

def simulate_entropy_cycle(cycles=10):
    # Energy parameters: E_in = Mechanical Stress, Q_deg = Degradation Heat
    # E_out = Recrystallization Work
    # Efficiency < 0.95 (Thermodynamic constraint)
    
    data = []
    e_in = 100.0  # Initial stress
    efficiency = 0.85
    
    for i in range(cycles):
        q_deg = e_in * 0.45  # 45% stress converts to heat
        e_out = (e_in + q_deg) * efficiency
        
        # Stability check (E_out must be <= E_in_total)
        # Re-crystallization consumes energy to restore rigidity
        status = "STABLE" if e_out <= (e_in + q_deg) else "UNSTABLE"
        
        data.append({
            "Cycle": i + 1,
            "Stress_In": round(e_in, 2),
            "Heat_Deg": round(q_deg, 2),
            "Work_Out": round(e_out, 2),
            "Efficiency": efficiency,
            "Status": status
        })
        
        # Feedback loop: E_in for next cycle depends on remnant strain
        e_in = e_out * 0.9
        
    return pd.DataFrame(data)

df_results = simulate_entropy_cycle(8)
print(df_results.to_string(index=False))

# SMILES representation for the PCL-based monomer unit
# PCL = O=C(OCCCC)
# Catalyst integration concept: C1=CC=C(C=C1)S(=O)(=O)O (Sulfonic acid mimic)
smiles_unit = "O=C(OCCCC)CCC"
print(f"\nSynthetic Monomer: {smiles_unit}")