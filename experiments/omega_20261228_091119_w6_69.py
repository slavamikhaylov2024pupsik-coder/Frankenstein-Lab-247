import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_nbf_efficiency():
    # PFAS degradation efficiency simulation
    # Efficiency capped below 95% (0.95)
    pollutant_load = np.linspace(10, 100, 6)
    base_efficiency = 0.94 
    
    # Simulate feedback response
    spikes_per_sec = pollutant_load * 0.85
    efficiency = base_efficiency - (spikes_per_sec * 0.0005)
    
    # Print table
    header = f"{'Load(mg/L)':<15} | {'Spikes(Hz)':<15} | {'Efficiency':<15}"
    print(header)
    print("-" * len(header))
    for i in range(len(pollutant_load)):
        print(f"{pollutant_load[i]:<15.2f} | {spikes_per_sec[i]:<15.2f} | {efficiency[i]:<15.4f}")

# SMILES for PFOA
pfas_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(pfas_smiles)
mw = Descriptors.MolWt(mol)

print(f"Target Molecule (PFOA) MW: {mw:.2f} g/mol\n")
simulate_nbf_efficiency()