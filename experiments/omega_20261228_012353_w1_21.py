import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_kavain = "COc1ccc(cc1)C2CC(=O)OC2=C"
mol = Chem.MolFromSmiles(smiles_kavain)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

time_steps = np.linspace(0, 10, 5)
degradation_rate = 0.05 * time_steps + 0.01  
power_generated = degradation_rate * 14.2    
tension_rigidity = 100.0 * np.exp(-0.1 * time_steps) 
efficiency = 88.5 - 2.5 * time_steps         

print("Step | Degradation(kg/s) | Power(W) | Rigidity(N/m) | Efficiency(%) | Kavain_MW | LogP")
print("-" * 88)
for i in range(len(time_steps)):
    print(f"{time_steps[i]:4.1f} | {degradation_rate[i]:17.4f} | {power_generated[i]:8.2f} | {tension_rigidity[i]:13.2f} | {efficiency[i]:13.2f} | {mw:9.2f} | {logp:4.2f}")