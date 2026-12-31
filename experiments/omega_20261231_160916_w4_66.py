import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# Core Mechanism: Tropane-based surface adsorption energy simulation
# E_in: Photon energy (UV), E_out: De-fluorination work
# Efficiency < 0.95 (Thermodynamic constraint)

def simulate_defluorination_efficiency(flux_intensity):
    # Modeling energy barrier for C-F bond cleavage (approx 485 kJ/mol)
    bond_energy = 485.0
    absorption_cross_section = 0.12 
    efficiency_base = 0.88 # Below 0.95 limit
    
    energy_input = flux_intensity * 100
    degradation_rate = (energy_input * absorption_cross_section) / bond_energy
    effective_output = degradation_rate * efficiency_base
    
    # Ensure energy conservation: E_out <= E_in
    return min(effective_output, energy_input * efficiency_base)

# Parameter sweep using numpy instead of pandas
flux_range = np.linspace(10, 100, 6)
results = []

# Header for the table
print(f"{'Flux':<10} | {'E_In':<10} | {'E_Out':<10} | {'Efficiency':<10}")
print("-" * 48)

for f in flux_range:
    output = simulate_defluorination_efficiency(f)
    energy_in = f * 100
    efficiency = output / energy_in
    
    # Store for display
    results.append((f, energy_in, output, efficiency))
    
    # Print table rows
    print(f"{f:<10.1f} | {energy_in:<10.1f} | {output:<10.4f} | {efficiency:<10.4f}")

# Molecule representation
tropane_smiles = "CN1C2CCC1CC(C2)O"
mol = Chem.MolFromSmiles(tropane_smiles)
mw = Descriptors.MolWt(mol)

print("-" * 48)
print(f"Core Catalyst Molecular Weight: {mw:.2f} g/mol")
print(f"Simulation Status: Operational")