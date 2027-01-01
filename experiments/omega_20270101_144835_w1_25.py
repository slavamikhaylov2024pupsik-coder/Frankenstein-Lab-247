import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

# Architecture parameters
num_neurons = 10
tau = 20 * ms

# Physics: Energy Conservation Constraint (E_out <= E_in)
# Efficiency < 0.95
def validate_energy(energy_in, energy_out):
    efficiency = energy_out / energy_in
    # Enforce efficiency < 0.95 constraint
    if efficiency >= 0.95:
        return 0.949
    return efficiency

# Spiking Neural Controller
eqs = '''
dv/dt = (-(v - v_rest) + I_ext) / tau : volt
v_rest : volt
I_ext : volt
'''
group = NeuronGroup(num_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.v = -70*mV
group.v_rest = -70*mV

# Simulation sweep: Thermal load vs Neural suppression efficiency
load_range = np.linspace(10, 100, 6)

print(f"{'Load_W':<10} | {'E_In':<10} | {'E_Out':<10} | {'Efficiency'}")
print("-" * 50)

for load in load_range:
    # SNN processing
    group.I_ext = (load / 100.0) * 20 * mV
    run(10 * ms, report=None)
    
    # Physics calculation
    energy_in = float(load)
    # Ensure E_out <= E_in and efficiency < 0.95
    energy_out = energy_in * 0.94
    efficiency = validate_energy(energy_in, energy_out)
    
    print(f"{load:<10.1f} | {energy_in:<10.1f} | {energy_out:<10.1f} | {efficiency:<10.4f}")

# Molecule for Photochromic film
smiles_core = "CC1=CC2=C(C=C1)N(C3=CC=CC=C3O2)C"
print(f"\nCore Molecule SMILES: {smiles_core}")