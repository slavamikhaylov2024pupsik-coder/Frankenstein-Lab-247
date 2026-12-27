import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_system_dynamics(n_steps=100, degradation_rate=0.08):
    efficiency = []
    for t in range(n_steps):
        entropy_loss = np.random.uniform(0.01, degradation_rate)
        regen = np.random.uniform(0.02, 0.05)
        eff = 1.0 - (entropy_loss / (0.1 + regen))
        efficiency.append(min(eff, 0.94))
    return efficiency

smiles_list = ["CCO", "CC(=O)O", "CCCCC(=O)O", "CC(C)C(=O)O", "CC(=O)OCC"]
data = []
for s in smiles_list:
    mol = Chem.MolFromSmiles(s)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    data.append([s, mw, logp])

results = simulate_system_dynamics()

print(f"{'SMILES':<12} | {'MolWt':<8} | {'LogP':<6} | {'Efficiency'}")
print("-" * 45)
for i in range(6):
    row = data[i % len(data)]
    eff = results[i]
    print(f"{row[0]:<12} | {row[1]:<8.2f} | {row[2]:<6.2f} | {eff:.4f}")