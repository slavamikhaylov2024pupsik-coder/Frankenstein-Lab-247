import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# Define functional polymer interface (SMILES)
polymer_smiles = "C=C(C)C(=O)OCC(O)CN"
mol = Chem.MolFromSmiles(polymer_smiles)
mw = Descriptors.MolWt(mol)

# Physics: Polymer micro-sensor simulation
# Energy conservation constraint: E_out <= E_in (Eff <= 0.95)
def simulate_sensor(n_points=6):
    # Sweep variables: Microplastic concentration and Aging factor
    conc = np.linspace(0.1, 1.0, n_points)
    age = np.linspace(0.01, 0.5, n_points)
    
    print(f"{'Conc':<10} | {'Age':<10} | {'Energy_In':<12} | {'Efficiency':<12} | {'Energy_Out':<12}")
    print("-" * 65)
    
    for i in range(n_points):
        e_in = 1.5 * conc[i]
        eff = 0.85 * (1.0 - age[i]) # Degradation loss, strictly < 0.95
        e_out = e_in * eff
        
        print(f"{conc[i]:<10.2f} | {age[i]:<10.2f} | {e_in:<12.4f} | {eff:<12.4f} | {e_out:<12.4f}")

if __name__ == "__main__":
    simulate_sensor()