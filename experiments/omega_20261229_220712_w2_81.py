import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_cycle(flux_range):
    results = []
    for flux in flux_range:
        mu = 0.5 * np.tanh(flux * 0.1) 
        efficiency = 0.94 * (1 - np.exp(-mu))
        energy_in = float(flux)
        energy_out = float(energy_in * efficiency)
        net_retention = float(energy_in - energy_out)
        
        results.append({
            "Thermal_Flux": float(flux),
            "Neural_Damping": float(round(mu, 4)),
            "Energy_In": float(round(energy_in, 2)),
            "Energy_Out": float(round(energy_out, 2)),
            "Efficiency": float(round(efficiency, 3)),
            "Net_Retention": float(round(net_retention, 2))
        })
    return results

flux_sweep = np.linspace(10, 60, 6)
results_data = validate_cycle(flux_sweep)

monomer_smiles = "CC(=O)NC(CC1=CC=CC=C1)C(=O)O"
mol = Chem.MolFromSmiles(monomer_smiles)
mol_weight = Descriptors.ExactMolWt(mol)

print("--- System Thermodynamic Sweep ---")
header = f"{'Thermal_Flux':<14} | {'Neural_Damping':<14} | {'Energy_In':<10} | {'Energy_Out':<11} | {'Efficiency':<10} | {'Net_Retention':<13}"
print(header)
print("-" * len(header))

for row in results_data:
    print(f"{row['Thermal_Flux']:<14.1f} | {row['Neural_Damping']:<14.4f} | {row['Energy_In']:<10.2f} | {row['Energy_Out']:<11.2f} | {row['Efficiency']:<10.3f} | {row['Net_Retention']:<13.2f}")

mean_efficiency = sum(r['Efficiency'] for r in results_data) / len(results_data)

print(f"\nCore Monomer SMILES: {monomer_smiles}")
print(f"Monomer Exact Molecular Weight: {mol_weight:.2f}")
print(f"Mean Cycle Efficiency: {mean_efficiency:.3f}")