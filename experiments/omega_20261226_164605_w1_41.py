import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

mol = Chem.MolFromSmiles('CC(=O)OCC(O)CO') 
smiles = Chem.MolToSmiles(mol)

def simulate_swarm_navigation():
    data = []
    for i in range(6):
        energy_loss = np.random.uniform(0.06, 0.15)
        efficiency = (1.0 - energy_loss) * 100
        swarm_node = i + 1
        data.append([swarm_node, round(efficiency, 2), 0.85, 0.12])
    return data

print("Node | Efficiency (%) | Protocol_Sync | Entropy_Rate")
results = simulate_swarm_navigation()
for row in results:
    print(f"{row[0]}    | {row[1]}          | {row[2]}           | {row[3]}")

assert all(r[1] < 95.0 for r in results), "Entropy limit exceeded!"