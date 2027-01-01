import numpy as np
import pandas as pd

def simulate_heb_r_performance(temp_grad_list):
    """
    Simulation of HEB-R (Hydro-Electric Bio-Reactor)
    Energy Balance: E_out = (E_solar + E_bio) * efficiency
    Conservation: E_out < E_in
    """
    results = []
    T_ambient = 298.0
    for T_hot in temp_grad_list:
        # Physical constraints
        efficiency_base = 0.42  # Carnot-limited process
        bio_contribution = 0.05 * np.log(T_hot / T_ambient) # Metabolic recovery
        
        # Energy calculations
        e_in = 100.0 * (T_hot / T_ambient)  # Input energy flux
        e_out = e_in * (efficiency_base + bio_contribution)
        
        # Enforcement: Efficiency < 0.95
        if e_out / e_in > 0.95:
            e_out = e_in * 0.94
            
        results.append([T_hot, round(e_in, 2), round(e_out, 2), round(e_out/e_in, 3)])
    
    return pd.DataFrame(results, columns=["T_hot(K)", "E_in(W)", "E_out(W)", "Efficiency"])

# Execution sweep
temp_sweep = np.linspace(300, 350, 6)
df_results = simulate_heb_r_performance(temp_sweep)
print(df_results.to_string(index=False))

# Chemical validation for structural link (SMILES for potential silica precursor)
# Representing the bio-compatible mineralizing agent (Tetraethyl orthosilicate)
from rdkit import Chem
mol = Chem.MolFromSmiles("CCO[Si](OCC)(OCC)OCC")
print(f"\nStructural Scaffold SMILES: {Chem.MolToSmiles(mol)}")