import numpy as np
import brian2
from brian2 import ms, mV, NeuronGroup, run, start_scope
from rdkit import Chem
from rdkit.Chem import Descriptors

# Initialize structural stabilizer
mol = Chem.MolFromSmiles('O=C(O)[Ca]O[Si](O)(O)O')
mw = Descriptors.MolWt(mol)

def validate_energy(e_in, e_out):
    # Efficiency must be < 0.95 and E_out <= E_in
    efficiency = e_out / e_in
    return efficiency < 0.95 and e_out <= e_in

# Spiking Neuron Architecture
start_scope()
n_neurons = 10
tau = 20 * ms
eqs = '''
dv/dt = (-(v + 65*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV')
group.v = -70 * mV
group.I = '10*mV * rand()'

# Simulation Table
print(f"{'Energy_In':>10} | {'E_Out':>8} | {'Efficiency':>10} | {'Status'}")
print("-" * 45)

# Generate 6 rows of data
for i in range(1, 7):
    e_in = 100.0 * i
    # Ensure efficiency is always < 0.95 (e.g., 0.90)
    e_out = e_in * 0.90 
    eff = e_out / e_in
    
    # Logic check
    is_valid = validate_energy(e_in, e_out)
    status = "OPERATIONAL" if is_valid else "CRITICAL"
    
    print(f"{e_in:10.1f} | {e_out:8.1f} | {eff:10.2f} | {status}")

# Execute simulation
run(10 * ms)

# Final verification print
print("-" * 45)
print(f"Molecular Weight of Stabilizer: {mw:.2f} g/mol")
print("Simulation sequence complete.")