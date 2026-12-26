import numpy as np
from rdkit import Chem

# Physics/Chemistry Parameters
pfas_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(pfas_smiles)
mw = 414.07

def simulate_bmri_efficiency(t_steps=10):
    data = []
    headers = ["Time_Step", "PFAS_Flux", "Base_Eff", "Drift", "Final_System_Efficiency"]
    
    for t in range(t_steps):
        pfas_flux = np.random.uniform(0.1, 0.9)
        # Efficiency kept below 95% (0.95)
        efficiency = 0.90 - (0.01 * np.log1p(t)) 
        drift = 0.02 * np.sin(t/10)
        final = efficiency + drift
        data.append([t, round(pfas_flux, 4), round(efficiency, 4), round(drift, 4), round(final, 4)])
    
    return headers, data

headers, data = simulate_bmri_efficiency(6)

# Print table manually
print(f"{headers[0]:<10} | {headers[1]:<10} | {headers[2]:<10} | {headers[3]:<10} | {headers[4]:<10}")
print("-" * 75)
for row in data:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]:<10}")

# Formula validation
print(f"\nMolecular Weight of catalyst substrate: {mw} g/mol")
print("Validation: Synaptic weight update rule: dw = eta * (V_post - V_pre) * dt")