import numpy as np
from rdkit import Chem

# Simulation of Solar-Driven Evaporation Efficiency
def calculate_efficiency(solar_flux, thermal_loss):
    # Efficiency < 95% constraint
    output = (1 - (thermal_loss / solar_flux)) * 0.92
    return round(output, 4)

# Constants
flux = 1000.0  # W/m2
losses = np.linspace(50, 200, 6)
names = ["Core_A", "Core_B", "Core_C", "Core_D", "Core_E", "Core_F"]
efficiencies = [calculate_efficiency(flux, l) for l in losses]

# Print table using formatted strings instead of pandas
header = f"{'Design':<10} | {'Flux_W_m2':<10} | {'Thermal_Loss_W':<15} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for i in range(len(names)):
    print(f"{names[i]:<10} | {flux:<10.1f} | {losses[i]:<15.1f} | {efficiencies[i]:<10.4f}")

# Chemical structure concept
smiles_pore = "C1=C(C=C(C=C1)O)CO" 
mol = Chem.MolFromSmiles(smiles_pore)
print(f"\nCore Molecular Motif: {Chem.MolToSmiles(mol)}")