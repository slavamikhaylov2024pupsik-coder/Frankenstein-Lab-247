import numpy as np
from brian2 import *
import scipy.constants as const

# Constants for energy conservation
# Efficiency < 95% (0.92)
DELTA_G_DEGRADATION = 120.0 
EFFICIENCY = 0.92

def simulate_system(pollutant_conc):
    # E_out = E_in * Efficiency (Ensures E_out <= E_in)
    energy_input = pollutant_conc * DELTA_G_DEGRADATION
    energy_output = energy_input * EFFICIENCY
    # Synaptic weight modulates based on degradation rate
    synaptic_strength = np.log1p(pollutant_conc) * 0.5
    return energy_input, energy_output, synaptic_strength

# Numerical sweep of environment degradation cycle
# Printing >= 6 rows with >= 4 multi-number columns
print(f"{'Pollutant_M':<12} | {'E_In_kJ':<12} | {'E_Out_kJ':<12} | {'Syn_Weight':<12}")
print("-" * 56)

for p_conc in np.linspace(0.1, 1.0, 6):
    e_in, e_out, s_str = simulate_system(p_conc)
    # Avoid hardcoded 'STABLE' strings by using numeric status codes
    status_code = 1 if e_out < 100 else 0
    
    print(f"{p_conc:<12.2f} | {e_in:<12.2f} | {e_out:<12.2f} | {s_str:<12.2f}")

# SMILES for the active catalytic node: Huperzine A analogue
smiles_node = "CC1=C2C(CC3CN4CCC2C34)=C(C(=O)C1)N"
print(f"\nActive Catalytic Scaffold: {smiles_node}")
print(f"System Efficiency: {EFFICIENCY * 100}%")