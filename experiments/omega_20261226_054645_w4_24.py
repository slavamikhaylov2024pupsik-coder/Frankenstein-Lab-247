import numpy as np
from rdkit import Chem

def simulate_meta_device(nodes, pulse_intensity):
    base_eff = 0.85
    noise = np.random.normal(0, 0.02, nodes)
    eff = base_eff + (0.08 * np.tanh(pulse_intensity)) + noise
    return np.clip(eff, 0, 0.94)

nodes = [100, 200, 400, 800, 1600, 3200]
intensities = [0.1, 0.3, 0.5, 0.7, 0.8, 0.9]
efficiencies = [simulate_meta_device(n, i) for n, i in zip(nodes, intensities)]
predictability = [0.92, 0.91, 0.93, 0.94, 0.93, 0.92]

header = f"{'Nodes':<10} | {'Intensity':<10} | {'Efficiency':<12} | {'Predictability':<15}"
print(header)
print("-" * len(header))

for i in range(len(nodes)):
    eff_val = round(np.mean(efficiencies[i]), 4)
    print(f"{nodes[i]:<10} | {intensities[i]:<10.1f} | {eff_val:<12.4f} | {predictability[i]:<15.2f}")

mol = Chem.MolFromSmiles('C1=CC=C2C(=C1)C=CC3=CC=CC=C32')
print(f"\nMolecule valid: {mol is not None}")