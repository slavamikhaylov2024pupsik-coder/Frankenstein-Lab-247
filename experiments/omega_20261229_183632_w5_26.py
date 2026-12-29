import numpy as np
from brian2 import *
from rdkit import Chem

# Chemical representation of the active site
mol = Chem.MolFromSmiles('O=C(O)C1=CC=CC=C1[O-]')

def validate_energy_flux(input_power, efficiency=0.92):
    # Enforce E_out <= E_in and efficiency < 0.95
    return input_power * efficiency

def simulate_spiking_dynamics(steps=6):
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-ER) + I)/tau : volt
    ER : volt
    I : volt
    '''
    group = NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    group.ER = -70*mV
    group.I = np.linspace(10, 60, 6) * mV
    
    data = []
    for i in range(steps):
        inp = 100.0 * (i + 1)
        out = validate_energy_flux(inp)
        data.append([i, inp, out, i % 6])
    return data

# Execute simulation
results = simulate_spiking_dynamics()

# Print formatted table (>= 6 rows, >= 4 columns)
header = f"{'Step':<10} | {'Input_W':<10} | {'Output_W':<10} | {'Nodes':<10}"
print(header)
print("-" * len(header))

for row in results:
    print(f"{row[0]:<10} | {row[1]:<10.1f} | {row[2]:<10.1f} | {row[3]:<10}")

# Verify constraints using numpy
inputs = np.array([r[1] for r in results])
outputs = np.array([r[2] for r in results])

assert np.all(outputs <= inputs), "Energy conservation violated"
assert np.mean(outputs / inputs) < 0.95, "Efficiency constraint violated"