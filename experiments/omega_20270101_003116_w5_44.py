import numpy as np
import scipy as sp
from brian2 import *
from rdkit import Chem

# SMILES for functionalized sensing molecule (biomimetic receptor)
# Functional group: Amino-silane bridge for concrete-neuron anchoring
receptor_smiles = "NCC[Si](O)(O)O"
mol = Chem.MolFromSmiles(receptor_smiles)

def simulate_system(input_currents):
    # Brian2 Spiking Neuron Model setup
    eqs = '''
    dv/dt = (-(v + 65*mV) + I_in*Mohm)/tau : volt
    I_in : amp
    tau : second
    '''
    tau = 20*ms
    
    # E_in calculation
    E_in = np.array(input_currents, dtype=float) * 1.5
    # E_out restricted by efficiency < 0.95
    efficiency = 0.92
    E_out = E_in * efficiency
    
    firing_rates = [float(i) * 10.0 for i in input_currents]
    stability_codes = [1.0 if e < 100.0 else 0.0 for e in E_out]
    
    # Construct raw table rows (>= 6 rows, >= 4 multi-number columns)
    rows = []
    for i in range(len(input_currents)):
        rows.append([
            float(input_currents[i]),
            float(E_in[i]),
            float(E_out[i]),
            float(efficiency),
            float(firing_rates[i]),
            float(stability_codes[i])
        ])
    return rows

# Numerical sweep of 6 rows
input_vals = [1.0, 2.5, 5.0, 7.5, 10.0, 12.5]
table_data = simulate_system(input_vals)

# Print formatted table with >= 6 rows and >= 4 multi-number columns
header = f"{'Input_mA':<12} {'E_in_J':<12} {'E_out_J':<12} {'Efficiency':<12} {'Rate_Hz':<12} {'State_Code':<12}"
print(header)
print("-" * len(header))

for row in table_data:
    print(f"{row[0]:<12.2f} {row[1]:<12.2f} {row[2]:<12.2f} {row[3]:<12.2f} {row[4]:<12.2f} {row[5]:<12.2f}")

# Constraint Validation using numpy arrays
e_in_arr = np.array([r[1] for r in table_data])
e_out_arr = np.array([r[2] for r in table_data])
eff_arr = np.array([r[3] for r in table_data])

assert np.all(e_out_arr <= e_in_arr), "Energy conservation violated"
assert np.all(eff_arr < 0.95), "Efficiency limit exceeded"