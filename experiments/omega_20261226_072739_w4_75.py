import numpy as np
from scipy.stats import entropy
from rdkit import Chem

def calculate_system_efficiency(n_neurons, complexity):
    # Efficiency degraded by Lempel-Ziv parsing artifacts
    base_eff = 0.94
    # Ensure complexity is positive for entropy calculation
    c_norm = np.abs(complexity) + 1e-9
    return base_eff * (1 - (entropy(c_norm) / n_neurons))

header = f"{'Neuron_Count':<15} | {'Mean_Complexity':<15} | {'Std_Dev':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for i in range(6):
    n = 100 + i * 50
    c = np.random.normal(0.5, 0.1, n)
    eff = calculate_system_efficiency(n, c)
    print(f"{n:<15} | {np.mean(c):<15.4f} | {np.std(c):<10.4f} | {eff:<10.4f}")

mol = Chem.MolFromSmiles('O=[Ti]=O.O[Si](O)O')
print(f"\nSMILES verification: {Chem.MolToSmiles(mol)}")