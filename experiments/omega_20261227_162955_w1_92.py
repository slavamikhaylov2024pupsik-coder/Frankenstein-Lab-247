import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp

# Use SymPy for symbolic calculation of synaptic weight decay
t = sp.symbols('t')
decay_func = sp.exp(-0.1 * t)
weights = [float(decay_func.subs(t, i)) for i in range(6)]

# SMILES for Huperzine A
hup_a_smiles = "CC1=C2C(C3(CC(C2)N)C)C(=O)C1=CCN3"
mol = Chem.MolFromSmiles(hup_a_smiles)
mol_weight = Descriptors.MolWt(mol)

def simulate_adaptation():
    # Using list of lists instead of pandas DataFrame
    header = ["Scenario", "Noise_Level", "Efficiency"]
    data = [header]
    
    for i in range(6):
        noise = np.random.uniform(0.05, 0.15)
        efficiency = (1 - noise) * weights[i] * 100
        
        # Ensure efficiency is strictly < 95%
        if efficiency >= 95:
            efficiency = 94.9
            
        data.append([i + 1, round(noise, 3), round(efficiency, 2)])
    return data

results = simulate_adaptation()

# Print table manually to avoid pandas dependency
for row in results:
    print(f"{str(row[0]):<10} | {str(row[1]):<12} | {str(row[2]):<10}")

print(f"\nTarget Molecule Weight: {mol_weight:.2f} g/mol")