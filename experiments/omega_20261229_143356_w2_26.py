import numpy as np
from scipy.constants import R
from scipy.optimize import minimize

def calculate_osmo_rigidity(crack_density, salinity, T=298.15):
    """
    Calculates the effective Young's Modulus of the meta-material 
    based on the degradation-powered osmotic response.
    """
    # Base stiffness (A)
    E_base = 50.0  # GPa
    
    # Osmotic pressure contribution (non-A) derived from Haloferax logic
    # Pi = iMRT
    van_t_hoff_factor = 2.1 
    molarity = salinity * (1 + crack_density * 0.5) # Degradation increases concentration
    osmotic_pressure = van_t_hoff_factor * molarity * R * T / 1e6 # in MPa
    
    # Interaction: Residual stress shielding
    shielding_factor = np.tanh(crack_density * 10) 
    
    effective_stiffness = E_base * (1 - crack_density) + (osmotic_pressure * shielding_factor * 0.01)
    
    # Efficiency is capped below 95% due to entropy of degradation
    efficiency = min(94.8, (effective_stiffness / E_base) * 100)
    
    return effective_stiffness, efficiency, osmotic_pressure

# Simulation data generation for the table
crack_levels = [0.0, 0.05, 0.1, 0.2, 0.4, 0.8]
salinity_env = 4.5 # Molar

print(f"{'Crack Den.':<12} | {'Salinity (M)':<12} | {'Osm. P (MPa)':<12} | {'Eff. E (GPa)':<12} | {'Efficiency %':<12} | {'State':<12}")
print("-" * 95)

for cd in crack_levels:
    e_eff, eff_perc, osm_p = calculate_osmo_rigidity(cd, salinity_env)
    state = "Rigid" if cd < 0.2 else "Hybrid"
    molarity = salinity_env * (1 + cd * 0.5)
    print(f"{cd:<12.2f} | {molarity:<12.2f} | {osm_p:<12.2f} | {e_eff:<12.2f} | {eff_perc:<12.2f} | {state:<12}")

# SMILES for the healing agent
healing_agent_smiles = "CC1=CC(=O)C2=C(C1)C(C(C2)C(=O)O)OC(=O)C"
print(f"\n[FORMULA_SMILES]: {healing_agent_smiles}")
print(f"[PHYSICS_STRESS_MODEL]: Residual shielding factor (S) = tanh(rho * 10)")