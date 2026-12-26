import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def build_weaver_model():
    smiles = "CCCC1=CC=C(C=C1)C2=CC=C(C=C2)C#N"
    mol = Chem.MolFromSmiles(smiles)
    logp = Descriptors.MolLogP(mol)
    
    stimuli = np.linspace(0.1, 1.0, 6)
    results = []
    
    for s in stimuli:
        efficiency = 0.90 - (s * 0.05)
        firing_rate = (s * 100) / (1 + 0.1 * logp)
        results.append({
            "Stimulus_Intensity": round(s, 2),
            "Physical_Eff": round(efficiency, 3),
            "Firing_Rate_Hz": round(firing_rate, 2),
            "Lattice_State": int(s * 10)
        })
    return results

data = build_weaver_model()

print(f"{'Stimulus_Intensity':<20} | {'Physical_Eff':<15} | {'Firing_Rate_Hz':<15} | {'Lattice_State':<15}")
print("-" * 75)
for row in data:
    print(f"{row['Stimulus_Intensity']:<20} | {row['Physical_Eff']:<15} | {row['Firing_Rate_Hz']:<15} | {row['Lattice_State']:<15}")