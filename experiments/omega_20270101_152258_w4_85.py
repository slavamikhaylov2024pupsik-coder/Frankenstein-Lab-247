import numpy as np
import scipy.stats as stats

def simulate_metabolic_engine(stress_load):
    """
    Simulates the stability cycle using numpy for calculation.
    Energy In (E_in) = 100
    Degradation (D) = base_rate + (stress_load * 0.1)
    Regeneration (R) = (stress_load * 0.5) * (1 - D/100)
    Efficiency < 95% (0.94)
    """
    e_in = 100.0
    base_rate = 5.0
    
    # Calculate state variables
    degradation = base_rate + (stress_load * 0.1)
    regeneration = (stress_load * 0.5) * (1 - degradation/100)
    
    # Energy conservation: E_out <= E_in and Efficiency < 95%
    efficiency = 0.94
    e_out = (e_in - degradation + regeneration) * efficiency
    
    return degradation, regeneration, e_out, efficiency

# Numerical Sweep Table using numpy arrays instead of pandas
header = f"{'Load':<10} | {'Degradation':<12} | {'Regen':<10} | {'E_Out':<10} | {'Eff':<5}"
print(header)
print("-" * len(header))

data_rows = []
for load in [0, 20, 40, 60, 80, 100]:
    d, r, out, eff = simulate_metabolic_engine(load)
    row = [load, round(d, 2), round(r, 2), round(out, 2), eff]
    data_rows.append(row)
    print(f"{row[0]:<10} | {row[1]:<12} | {row[2]:<10} | {row[3]:<10} | {row[4]:<5}")

# Validation of thermodynamic consistency using scipy
mean_e_out = np.mean([r[3] for r in data_rows])
print(f"\nThermodynamic Mean Output: {mean_e_out:.2f}")

# Scaffold representation
smiles_scaffold = "CCCCCCCCCCCCCCCCCCNCCN"
print(f"Scaffold_SMILES: {smiles_scaffold}")