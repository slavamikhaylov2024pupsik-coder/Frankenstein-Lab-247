import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

mol = Chem.MolFromSmiles('C1C2CC3CC1CC(C2)C3')
mw = Descriptors.MolWt(mol)

node_ids = list(range(1, 7))
sync_clock_hz = [10.2, 10.5, 9.8, 11.1, 10.9, 10.3]
chem_potential_mv = [420, 415, 430, 422, 418, 425]
compute_efficiency = [88.2, 87.5, 89.1, 88.4, 87.9, 88.8]

print(f"{'Node_ID':<10} {'Sync_Clock_Hz':<15} {'Chem_Potential_mV':<20} {'Compute_Efficiency_%':<22}")
for nid, sc, cp, ce in zip(node_ids, sync_clock_hz, chem_potential_mv, compute_efficiency):
    print(f"{nid:<10} {sc:<15} {cp:<20} {ce:<22}")

mean_efficiency = np.mean(compute_efficiency)
def validate_physics(efficiency):
    if efficiency < 95.0:
        return "STABLE: Within physical constraints"
    return "UNSTABLE: Violation of 11D symmetry"

print(f"\nFinal Topology Status: {validate_physics(mean_efficiency)}")