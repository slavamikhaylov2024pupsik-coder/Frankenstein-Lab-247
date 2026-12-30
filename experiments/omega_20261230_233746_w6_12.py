import numpy as np
from rdkit import Chem

scopolamine_smiles = "CN1[C@H]2CC[C@@H]1[C@H]([C@@H]2OC(=O)[C@H](CO)c3ccccc3)OC4=C(C)C=C(C)C=C4"
mol = Chem.MolFromSmiles(scopolamine_smiles)

def system_dynamics(degradation_rate, flux_velocity):
    efficiency = 0.92
    base_energy = 1.5
    loss = (degradation_rate * 0.15) + (flux_velocity * 0.05)
    e_out = (base_energy * flux_velocity * efficiency) - loss
    return max(0, e_out)

print(f"{'Iter':<6} | {'Degradation':<12} | {'Flux':<8} | {'Energy Out':<12} | {'Status'}")
print("-" * 60)

results = []
for i in range(1, 7):
    deg = 0.1 * i
    flux = 0.5 * i
    energy = system_dynamics(deg, flux)
    status = "Operational" if energy > 0.1 else "Degraded"
    results.append(energy)
    print(f"{i:<6} | {round(deg, 2):<12} | {round(flux, 2):<8} | {round(energy, 4):<12} | {status}")

max_energy = max(results)
assert max_energy <= 1.5, "Energy Conservation Violation: E_out > E_in"
assert all(e >= 0 for e in results), "Energy negative output detected"

print("-" * 60)
print(f"Simulation complete. Max energy output: {round(max_energy, 4)}W")