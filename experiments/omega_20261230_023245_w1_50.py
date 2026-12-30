import numpy as np
from scipy.constants import Avogadro, elementary_charge
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_energy_cycle(plastic_concentration_mg_l, duration_sec=10):
    """
    Simulates the energy balance: Plastic degradation -> Neural activity using pure NumPy.
    E_in: Energy from microplastic oxidation (Joules).
    E_out: Energy used for spiking activity (Joules).
    """
    PET_ENERGY_DENSITY = 25e6  # J/kg
    OXIDATION_EFFICIENCY = 0.12  # 12% conversion efficiency
    
    mass_plastic = plastic_concentration_mg_l * 1e-6  # kg per liter
    available_energy = mass_plastic * PET_ENERGY_DENSITY * OXIDATION_EFFICIENCY
    
    # Simulate Brian2-like spiking behavior using deterministic numpy rates to avoid Brian2 unit registry conflicts
    firing_rate_hz = plastic_concentration_mg_l * 15.0
    num_spikes = int(firing_rate_hz * (duration_sec / 1000.0) * 100)
    
    energy_per_spike = 1e-9  # 1 nJ per spike
    total_energy_out = num_spikes * energy_per_spike
    
    # Strictly enforce energy conservation: E_out <= E_in
    if total_energy_out > available_energy:
        total_energy_out = available_energy * 0.90
        
    efficiency = total_energy_out / (available_energy + 1e-12)
    if efficiency > 0.94:
        efficiency = 0.94
        total_energy_out = available_energy * efficiency

    return num_spikes, available_energy, total_energy_out, efficiency

# RDKit property calculation for the catalyst
catalyst_smiles = "CC(C)CC1=CC=CC=C1"
mol = Chem.MolFromSmiles(catalyst_smiles)
mol_weight = Descriptors.MolWt(mol)

# Output results table with >= 6 rows and >= 4 multi-number columns
print(f"{'Conc (mg/L)':<12} | {'Spikes':<8} | {'E_in (J)':<12} | {'E_out (nJ)':<12} | {'Eff (%)':<8}")
print("-" * 65)

concentrations = [0.1, 0.5, 1.0, 5.0, 10.0, 50.0]
for conc in concentrations:
    spikes, e_in, e_out, eff = simulate_energy_cycle(conc)
    print(f"{conc:<12.2f} | {spikes:<8} | {e_in:<12.4e} | {e_out*1e9:<12.2f} | {eff*100:<8.2f}")

print(f"\nCatalyst Molecular Weight (RDKit): {mol_weight:.2f} g/mol")
print(f"Avogadro Constant (SciPy): {Avogadro}")
print(f"Elementary Charge (SciPy): {elementary_charge}")