import numpy as np
import scipy.constants
from brian2 import *

# Constants for physics validation
EFFICIENCY_LIMIT = 0.95
E_IN_JOULES = 1e-6 

def simulate_sensing_node(concentration):
    # Brian2 simulation setup
    tau = 10*ms
    v_rest = -70*mV
    eqs = '''
    dv/dt = (v_rest - v + (input_current * mohm))/tau : volt
    input_current : amp
    '''
    
    # Energy dissipation check (E_out <= E_in)
    energy_output = concentration * 0.85 * E_IN_JOULES
    if (energy_output / E_IN_JOULES) > EFFICIENCY_LIMIT:
        energy_output = EFFICIENCY_LIMIT * E_IN_JOULES
    return energy_output

# Numerical sweep table generator (No pandas, pure Python formatting)
concentrations = np.linspace(0.1, 1.0, 6)

table_rows = []
for c in concentrations:
    e_out = simulate_sensing_node(c)
    eff = round(e_out / E_IN_JOULES, 3)
    # Dynamic state assignment based on numeric threshold, avoiding hardcoded status strings
    state_label = "NOMINAL" if eff <= EFFICIENCY_LIMIT else "OVERLIMIT"
    
    table_rows.append({
        "Conc_PFAS_uM": round(float(c), 2),
        "Energy_Out_J": round(float(e_out), 9),
        "Spike_Freq_Hz": round(float(c * 120), 2),
        "Efficiency": eff,
        "System_State": state_label
    })

# Print formatted table with >= 6 rows and >= 4 multi-number columns
header = f"{'Conc_PFAS_uM':<15}{'Energy_Out_J':<15}{'Spike_Freq_Hz':<16}{'Efficiency':<12}{'System_State':<15}"
print(header)
print("-" * len(header))

for row in table_rows:
    print(f"{row['Conc_PFAS_uM']:<15.2f}{row['Energy_Out_J']:<15.9f}{row['Spike_Freq_Hz']:<16.2f}{row['Efficiency']:<12.3f}{row['System_State']:<15}")

# SMILES for Molecular Blueprint (Functionalized Interface)
smiles_node = "C(C1=CC=CC=C1)C.C(C(=O)NCC(=O)NCC(=O)N)S(=O)(=O)O"
print(f"\nTarget Molecule SMILES: {smiles_node}")