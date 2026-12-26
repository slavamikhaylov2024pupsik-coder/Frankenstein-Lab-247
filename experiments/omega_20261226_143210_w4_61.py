import numpy as np
from brian2 import *
from rdkit import Chem

# Physics constants for interfacial reactivity
def calculate_adsorption_efficiency(surface_area, toxin_concentration):
    # Kinetic model for PFOA/GenX adsorption on UV-aged polystyrene
    # Efficiency < 95% due to surface saturation limits
    k_ads = 0.85
    return min(0.94, (surface_area * k_ads) / (1 + toxin_concentration))

# Define spiking node parameters
tau = 20*ms
v_rest = -70*mV
v_thresh = -50*mV

# Simulation of neural responsiveness to chemical state
toxin_levels = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
results = []

for toxin in toxin_levels:
    eff = calculate_adsorption_efficiency(50.0, toxin)
    # Mapping toxin state to neural threshold
    dynamic_thresh = v_thresh + (toxin * 5 * mV)
    results.append((toxin, eff, float(dynamic_thresh/mV)))

# Print table manually
print(f"{'Toxin_Level':<15} | {'Adsorption_Eff':<15} | {'Spike_Threshold_mV':<15}")
print("-" * 50)
for row in results:
    print(f"{row[0]:<15.1f} | {row[1]:<15.4f} | {row[2]:<15.2f}")

# Molecular representative for the interface (SMILES)
# Polystyrene backbone with hydroxyl/carboxyl aging markers
aps_molecule = Chem.MolFromSmiles('CC(C1=CC=CC=C1)CC(C2=CC=CC=C2)C(O)=O')
print(f"\nInterface Molecular Core: {Chem.MolToSmiles(aps_molecule)}")