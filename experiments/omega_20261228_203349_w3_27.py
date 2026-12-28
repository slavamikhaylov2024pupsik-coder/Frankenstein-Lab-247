import numpy as np
from rdkit import Chem
from scipy.stats import entropy

# 1. Molecular scaffold (Polyethylene derivative)
mol = Chem.MolFromSmiles('CCCCCCCCCCCCCCCC')

# 2. Simulate degradation (Entropy injection and efficiency < 95%)
def simulate_degradation(steps=6):
    data = []
    for i in range(steps):
        # Efficiency strictly kept below 95% (e.g., starts at 0.94 and drops)
        efficiency = 0.94 - (i * 0.015) 
        accuracy = efficiency - np.random.uniform(0.01, 0.03)
        status = "STABLE" if accuracy > 0.8 else "DEGRADING"
        data.append([i, efficiency, accuracy, status])
    return data

results = simulate_degradation()

print(f"{'Step':<10} | {'Input_Eff':<10} | {'SNN_Acc':<10} | {'Status':<10}")
print("-" * 50)
for row in results:
    print(f"{row[0]:<10} | {row[1]:.4f}     | {row[2]:.4f}     | {row[3]:<10}")

# 3. Formula Verification
# SMILES representation of the sensing site: 
# PFOA SMILES: FC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(=O)O
pfoa = Chem.MolFromSmiles('FC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(=O)O')
entropy_val = entropy([1.0, 2.0, 3.0])
print(f"PFOA Atoms: {pfoa.GetNumAtoms()}, System Entropy: {entropy_val:.4f}")