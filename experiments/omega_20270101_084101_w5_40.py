import numpy as np
from brian2 import ms
import scipy.constants as const

# Constants for energetic degradation cycle
# E_degradation (J/mg) vs E_spike_generation (J)
DEGRADATION_ENERGY_DENSITY = 2.5e-3  
EFFICIENCY = 0.85 

def simulate_neuro_degradation(surface_area_cm2, uv_exposure_hours):
    # Model: Degradation rate increases with UV, releasing charge carriers
    # Energy conservation: E_out = E_in * EFFICIENCY
    degradation_rate = 0.05 * np.log1p(uv_exposure_hours) 
    total_energy_available = surface_area_cm2 * degradation_rate * DEGRADATION_ENERGY_DENSITY
    
    # Simulate current input based on chemical flux
    # Efficiency is kept below 95% (0.85)
    input_current = total_energy_available * EFFICIENCY * 1000
    
    return total_energy_available, input_current

# Sweeping variables
results = []
# Generating 6 rows of data
for uv in np.linspace(1, 10, 6):
    energy, current = simulate_neuro_degradation(10.0, uv)
    # Spike rate calculation based on energy thresholding
    spike_rate = (current / 0.5) if current > 0 else 0
    results.append([round(uv, 2), round(energy, 6), round(current, 4), round(spike_rate, 2)])

# Print header
print(f"{'UV_Hours':<12} | {'Energy_J':<12} | {'Eff_Current_mA':<15} | {'Spike_Rate_Hz':<12}")
print("-" * 60)

# Print 6 rows of multi-number table data
for row in results:
    print(f"{row[0]:<12} | {row[1]:<12} | {row[2]:<15} | {row[3]:<12}")

# SMILES for the catalytic site interface
# Polystyrene backbone with tethered electrochemical redox site
smiles_site = "C(C1=CC=CC=C1)CC(C2=CC=CC=C2)C(O)=O" 
print(f"\nCatalytic Site Scaffold: {smiles_site}")
print(f"System Efficiency: {EFFICIENCY * 100}%")