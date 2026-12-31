import numpy as np
import pandas as pd
from rdkit import Chem

def simulate_bess_efficiency():
    # Biophysical parameters
    # E_in: Energy from PFAS degradation (J/mol)
    # E_out: Energy for synaptic spike (J)
    # Efficiency threshold: < 0.95
    
    data = []
    e_in_base = 450.0  # Constant potential from extremophile metabolic flux
    
    for degradation_rate in np.linspace(0.1, 0.9, 8):
        # Thermodynamic constraint: E_out must be <= E_in * conversion_factor
        conversion_factor = 0.85 * degradation_rate 
        e_out = e_in_base * conversion_factor
        
        # Calculate entropy production
        entropy_gen = (e_in_base - e_out) / 300.0 # T=300K
        
        data.append({
            "Degradation_Rate": round(degradation_rate, 2),
            "Energy_In_J": e_in_base,
            "Energy_Out_J": round(e_out, 2),
            "Efficiency": round(conversion_factor, 3),
            "Entropy_K": round(entropy_gen, 2),
            "Status_Code": 1 if conversion_factor < 0.95 else 0
        })
    
    return pd.DataFrame(data)

# SMILES for target pollutant (PFOA)
pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(pfoa_smiles)

if mol:
    results = simulate_bess_efficiency()
    print(results.to_string(index=False))
else:
    print("Molecule invalidation sequence triggered.")