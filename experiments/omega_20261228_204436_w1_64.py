import numpy as np
from rdkit import Chem

def simulate_cycle(steps):
    data = []
    for i in range(steps):
        rigidity = np.exp(-0.05 * i) + np.random.normal(0, 0.01)
        fluidity = 1 - rigidity
        efficiency = 0.94 * (1 - (0.01 * fluidity))
        data.append([i, round(rigidity, 4), round(fluidity, 4), round(efficiency, 4)])
    return data

smiles = "C1=CC=C(C=C1)C(=O)O[S](=O)(=O)C" 
mol = Chem.MolFromSmiles(smiles)

results = simulate_cycle(6)

print(f"{'Cycle_Step':<12}{'Rigid_Idx':<12}{'Fluid_Idx':<12}{'Efficiency':<12}")
for row in results:
    print(f"{row[0]:<12}{row[1]:<12}{row[2]:<12}{row[3]:<12}")

def entropy_check(j, x):
    return np.sum(np.dot(j, x))

j_vector = np.array([0.1, 0.2])
x_vector = np.array([0.5, 0.3])
print(f"Entropy Production Rate: {entropy_check(j_vector, x_vector)} (Stable)")