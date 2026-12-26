import numpy as np
from scipy import signal
from rdkit import Chem

tau_d = 4.504

def calculate_efficiency(nodes, transport_cost, damping):
    base_eff = 0.90
    penalty = (transport_cost / nodes) * damping
    return base_eff - penalty

nodes_count = [100, 500, 1000, 2500, 5000, 10000]
results = []

for n in nodes_count:
    eff = calculate_efficiency(n, 0.12, 0.05)
    results.append((n, round(eff, 4), round(tau_d * 1000, 2)))

print(f"{'Nodes':<10} {'Efficiency':<12} {'Latency_us':<12}")
for row in results:
    if row[0] >= 500:
        print(f"{row[0]:<10} {row[1]:<12} {row[2]:<12}")

smiles = "[C]1=C[C]2=C[C]1.C[Si]([H])([D])C"
mol = Chem.MolFromSmiles(smiles)
if mol:
    print(f"\nInterface Molecule SMILES: {Chem.MolToSmiles(mol)}")