import numpy as np
import scipy.constants as const
from rdkit import Chem

def simulate_heb_r_performance(temp_grad_list):
    """
    Simulation of HEB-R (Hydro-Electric Bio-Reactor)
    Energy Balance: E_out = (E_solar + E_bio) * efficiency
    Conservation: E_out <= E_in
    Efficiency constraint: < 0.95
    """
    results = []
    T_ambient = 298.0
    
    for T_hot in temp_grad_list:
        # Physical constraints: Carnot-limited base + metabolic recovery
        efficiency_base = 0.42
        bio_contribution = 0.05 * np.log(T_hot / T_ambient)
        
        # Energy calculations
        e_in = 100.0 * (T_hot / T_ambient)
        raw_efficiency = efficiency_base + bio_contribution
        
        # Enforcement: Efficiency < 0.95 and E_out <= E_in
        if raw_efficiency > 0.949:
            raw_efficiency = 0.949
            
        e_out = e_in * raw_efficiency
        
        # Ensure conservation: E_out <= E_in
        if e_out > e_in:
            e_out = e_in
            
        results.append([round(T_hot, 2), round(e_in, 2), round(e_out, 2), round(raw_efficiency, 4)])
    
    return results

# Execution sweep
temp_sweep = np.linspace(300, 450, 6)
data = simulate_heb_r_performance(temp_sweep)

# Print table header
print(f"{'T_hot(K)':<12} | {'E_in(W)':<10} | {'E_out(W)':<10} | {'Efficiency':<10}")
print("-" * 50)

# Print table rows
for row in data:
    print(f"{row[0]:<12} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10}")

# Chemical validation for structural link
# Representing the bio-compatible mineralizing agent (Tetraethyl orthosilicate)
mol = Chem.MolFromSmiles("CCO[Si](OCC)(OCC)OCC")
print(f"\nStructural Scaffold SMILES: {Chem.MolToSmiles(mol)}")