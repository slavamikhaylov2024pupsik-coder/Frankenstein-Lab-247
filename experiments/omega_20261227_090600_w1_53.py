import numpy as np
import pandas as pd

# Constants for the Dissipative Oscillator
# Efficiency refers to (Data rate correction / Toxin degradation flux)
def simulate_oscillator(n_steps=6):
    data = []
    for i in range(n_steps):
        toxin_conc = 100 - (i * 12.5)  # Degradation gradient
        # Efficiency = (Mechanical coupling * Biological efficiency)
        # Paraconsistent constraint: efficiency < 0.95
        coupling_efficiency = 0.82 - (i * 0.03) 
        thz_bandwidth_ghz = 250 + (i * 15.2)
        
        data.append({
            "Step": i + 1,
            "Toxin_Mg_L": toxin_conc,
            "PCD_Curvature_Radius_mm": 5.0 + (i * 0.4),
            "THz_Bandwidth_GHz": thz_bandwidth_ghz,
            "System_Efficiency": round(coupling_efficiency, 3)
        })
    
    return pd.DataFrame(data)

df = simulate_oscillator()
print(df.to_string(index=False))

# SMILES representation of the synthetic ligand for PFAS capture
# Functionalized scaffold: Boron-doped diamond surface modified with amine-rich peptide
# SMILES: NCCCC(=O)Nc1ccc(cc1)B(O)O (simplified model)
smiles = "NCCCC(=O)Nc1ccc(cc1)B(O)O"
print(f"\nSynthetic Ligand SMILES: {smiles}")