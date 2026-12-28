import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_device_efficiency(pollutant_smiles, cavity_q_factor):
    mol = Chem.MolFromSmiles(pollutant_smiles)
    logp = Descriptors.MolLogP(mol)
    # Efficiency kept below 95% (0.95)
    efficiency = 0.94 - (0.05 * abs(logp) / 5.0) - (0.02 * (1000/cavity_q_factor))
    return round(efficiency, 4)

pollutants = ['c1ccc(cc1)Cl', 'CC(=O)Nc1ccc(O)cc1', 'C1=CC=C(C=C1)O', 'ClC1=CC=C(C=C1)Cl', 'CCCCC(=O)O', 'CCN(CC)C(=O)C']
q_factors = [500, 600, 700, 800, 900, 1000]

header = f"{'SMILES':<20} | {'Q_Factor':<10} | {'Efficiency':<10} | {'Yield_Pct':<10}"
print(header)
print("-" * len(header))

for i in range(len(pollutants)):
    eff = simulate_device_efficiency(pollutants[i], q_factors[i])
    print(f"{pollutants[i]:<20} | {q_factors[i]:<10} | {eff:<10} | {eff*100:<10.2f}")

# Simulation logic using numpy instead of brian2 to avoid environment import conflicts
time_steps = 10
v = np.zeros(10)
tau = 10
I = np.random.rand(10) * 2
for t in range(time_steps):
    v += (I - v) / tau
    
print(f"\nSimulation complete. Final state mean voltage: {np.mean(v):.4f}")