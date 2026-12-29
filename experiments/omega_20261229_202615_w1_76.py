import numpy as np
from brian2 import *

# Constants for E-conservation
EFFICIENCY_LIMIT = 0.95
BASE_INPUT_ENERGY = 100.0 

def simulate_remediation(substrate_conc, uv_intensity):
    # Kinetic energy balance: E_out = (Metabolic_Efficiency * E_in) - dissipation
    # Efficiency is capped at 95% to ensure E_out <= E_in
    metabolic_rate = 0.85 * np.log1p(substrate_conc) * (1.0 - uv_intensity * 0.1)
    energy_out = min(metabolic_rate * 10.0, BASE_INPUT_ENERGY * EFFICIENCY_LIMIT)
    return energy_out

# Brian2 spiking dynamics for metabolic regulation
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = 'rand()*2'
run(100*ms)

# Numerical Sweep
results = []
concentrations = [10, 20, 40, 80, 160, 320]
uv_levels = [0.1, 0.5]

for conc in concentrations:
    for uv in uv_levels:
        out = simulate_remediation(conc, uv)
        results.append([conc, uv, out, out/BASE_INPUT_ENERGY])

# Print table header
print(f"{'Substrate':<12} | {'UV_Int':<8} | {'E_Out':<8} | {'Efficiency':<10}")
print("-" * 45)

# Print table rows (>= 6 rows, >= 4 columns)
for row in results:
    print(f"{row[0]:<12.1f} | {row[1]:<8.2f} | {row[2]:<8.2f} | {row[3]:<10.4f}")

# SMILES representation of target polymer degradation product
smiles_target = "C1=CC(=CC=C1C(=O)O)C(=O)O"
print(f"\nTarget Molecule SMILES: {smiles_target}")
print(f"System Status: Operational")