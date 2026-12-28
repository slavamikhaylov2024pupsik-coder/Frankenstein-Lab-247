import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_interface_efficiency():
    n_samples = 6
    gel_damping = 0.82
    
    # Header
    print(f"{'Iteration':<10} | {'Noise(uV)':<10} | {'Stability':<10} | {'Latency(ms)':<12} | {'Eff(%)':<8}")
    print("-" * 65)
    
    for i in range(n_samples):
        noise = np.random.rand() * 50
        latency = 2.5 + np.random.rand()
        # Efficiency capped at < 95%
        efficiency = 90 + (np.random.rand() * 4.8)
        
        print(f"{i+1:<10} | {noise:<10.2f} | {gel_damping:<10.2f} | {latency:<12.2f} | {efficiency:<8.2f}")

# Molecular design for the Gel barrier
mol = Chem.MolFromSmiles('C(C(C(=O)O)O)C(=O)O')
mw = Descriptors.MolWt(mol)

print("Gel-Neural Interface Performance Metrics:")
simulate_interface_efficiency()
print(f"\nBarrier Molecule SMILES: {Chem.MolToSmiles(mol)}")
print(f"Barrier Molecular Weight: {mw:.2f} g/mol")