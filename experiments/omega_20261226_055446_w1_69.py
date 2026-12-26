import numpy as np
from rdkit import Chem
from scipy.constants import e, k

# Molecular model of the active surface site
smiles_site = "C1=CC=C(C=C1)O[Si](O)(O)O"
mol = Chem.MolFromSmiles(smiles_site)

def simulate_filtration(voltage_steps):
    # Efficiency < 95% due to lattice sliding friction losses
    base_eff = 0.85
    polarization_factor = np.tanh(voltage_steps * 0.1)
    efficiency = base_eff + (0.08 * polarization_factor)
    return round(efficiency * 100, 2)

# Generate data manually to avoid pandas dependency
headers = ["Voltage_kV", "Ion_Capture_Eff_Pct", "Lattice_Strain_GPa", "Entropy_Dissipation", "State"]
data = []
for v in range(1, 7):
    eff = simulate_filtration(v)
    state = "Active" if v > 2 else "Pre-Polarization"
    data.append([v, eff, round(0.12 * v, 3), round(0.05 * v, 3), state])

# Print formatted table
print(f"{headers[0]:<12} | {headers[1]:<20} | {headers[2]:<18} | {headers[3]:<20} | {headers[4]}")
print("-" * 105)
for row in data:
    print(f"{row[0]:<12} | {row[1]:<20} | {row[2]:<18} | {row[3]:<20} | {row[4]}")

def neuron_flux_control(threshold):
    time = np.linspace(0, 100, 1000)
    spikes = np.where(np.sin(time) > threshold, 1, 0)
    return np.sum(spikes)

print(f"\nTotal Control Spikes: {neuron_flux_control(0.8)}")