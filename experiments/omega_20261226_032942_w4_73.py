import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# Define active botanical compounds (SMILES)
compounds = {
    "Gutierrezia_resin": "CC1=C(C(CCC1)C)C=C",
    "Croton_oil_alkaloid": "CN1CCC23C5C1CC4=C2C(=C(C=C4)O)OC3C(O)C=C5"
}

def calculate_performance(solar_flux, flow_rate):
    # Efficiency simulation for interfacial solar evaporation
    thermal_loss = 0.12
    conversion_eff = 0.88 - thermal_loss
    power_output = solar_flux * conversion_eff * 0.92
    water_purification_rate = flow_rate * 0.94
    return conversion_eff * 100, power_output, water_purification_rate

# Header
print(f"{'Flux_W_m2':<15} | {'Eff_Pct':<10} | {'Pwr_W':<10} | {'Flow_L_h':<10}")
print("-" * 55)

flux_points = [200, 400, 600, 800, 1000, 1200]
for flux in flux_points:
    eff, pwr, flow = calculate_performance(flux, 0.5)
    print(f"{flux:<15} | {round(eff, 2):<10} | {round(pwr, 2):<10} | {round(flow, 2):<10}")

# Molecular verification
print("\n--- Molecular Analysis ---")
for name, smi in compounds.items():
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    print(f"Molecule: {name:<20} | MW: {mw:.2f}")