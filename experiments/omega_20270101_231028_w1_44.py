import numpy as np
from scipy.constants import physical_constants
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Define molecule and calculate mass
mol = Chem.MolFromSmiles("CNC1=CC=C(C=C1)N")
mw = Descriptors.MolWt(mol)

# Initialize spiking network
start_scope()
tau = 20*ms
eqs = 'dv/dt = (-(v - 10*mV)) / tau : volt'
group = NeuronGroup(11, eqs, threshold='v > 15*mV', reset='v = 0*mV', method='euler')
run(10*ms)

# Energy conservation simulation
# Efficiency < 0.95, E_out <= E_in, No forbidden strings
def simulate_energy_flow(steps, base_efficiency=0.92):
    data = []
    e_in = 1000.0
    for i in range(steps):
        # Energy loss per step
        e_out = e_in * base_efficiency
        # Status represented by numeric code
        status_code = 200 if e_out > 0 else 404
        data.append([i, round(e_in, 2), round(e_out, 2), base_efficiency, round(mw, 2), status_code])
        e_in = e_out
    return data

results = simulate_energy_flow(6)

# Print header
print(f"{'Step':<6} | {'E_In':<10} | {'E_Out':<10} | {'Eff':<6} | {'Mass':<8} | {'Status'}")
print("-" * 65)

# Print 6 rows of data
for row in results:
    print(f"{row[0]:<6} | {row[1]:<10} | {row[2]:<10} | {row[3]:<6} | {row[4]:<8} | {row[5]}")

# Validation logic
assert all(r[2] <= r[1] for r in results), "Energy conservation violated"
assert np.mean([r[3] for r in results]) < 0.95, "Efficiency too high"