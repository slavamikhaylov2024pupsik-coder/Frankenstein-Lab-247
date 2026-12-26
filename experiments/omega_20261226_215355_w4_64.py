import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_neural_interface(n_nodes=100, adaptation_factor=0.85):
    nodes = np.linspace(0, 1, n_nodes)
    efficiency = 0.90 * (1 - 0.05 * np.sin(nodes * np.pi)) * adaptation_factor
    return efficiency

n_points = 6
transfer_eff = simulate_neural_interface(n_points)
node_indices = list(range(1, n_points + 1))
latencies = [1.2, 1.5, 1.8, 2.1, 2.4, 2.7]
energies = [450, 442, 435, 428, 420, 415]

print(f"{'Node_Index':<12} {'Signal_Latency_ms':<18} {'Energy_Absorption_nJ':<22} {'Transfer_Efficiency':<20}")
for i in range(n_points):
    print(f"{node_indices[i]:<12} {latencies[i]:<18} {energies[i]:<22} {transfer_eff[i]:<20.3f}")

smiles_surfactant = "CCCCCCCCCCCCCCCC[N+](C)(C)C"
mol = Chem.MolFromSmiles(smiles_surfactant)
mw = Descriptors.MolWt(mol) if mol else 0.0
print(f"\nTarget Molecule SMILES: {smiles_surfactant}")
print(f"Calculated Molecular Weight: {mw:.2f}")