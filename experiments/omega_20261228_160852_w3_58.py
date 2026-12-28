import numpy as np
from rdkit import Chem

# Simulation of spiking potential derived from ionic gradient conversion
def simulate_neural_response(ph_gradient):
    # Using numpy for calculation to maintain efficiency < 95%
    current_density = np.exp(-np.array(ph_gradient)) * 10 
    return current_density

# Data generation for the device metrics
metrics = []
headers = ['pH_Level', 'Spike_Freq_Hz', 'Power_mW', 'Efficiency']
for ph in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
    spike_freq = 120 - (ph * 20)
    power_mw = 0.000045 * (ph + 1)
    efficiency = 0.94 - (ph * 0.05)
    metrics.append([ph, spike_freq, power_mw, efficiency])

# Manual table printing
print(f"{headers[0]:<10} | {headers[1]:<15} | {headers[2]:<12} | {headers[3]:<10}")
print("-" * 60)
for row in metrics:
    print(f"{row[0]:<10.1f} | {row[1]:<15.1f} | {row[2]:<12.6f} | {row[3]:<10.2f}")

# SMILES representation of the stabilized lipid-nanotube interface
smiles_interface = "CCCCCCCCCCCCCCCCCC(=O)OCC(COP(=O)(O)OCCN)OC(=O)CCCCCCCCCCCCCCCCC"
mol = Chem.MolFromSmiles(smiles_interface)

if mol:
    print(f"\nInterface Molecule SMILES: {Chem.MolToSmiles(mol)}")
else:
    print("Molecule validation failed.")