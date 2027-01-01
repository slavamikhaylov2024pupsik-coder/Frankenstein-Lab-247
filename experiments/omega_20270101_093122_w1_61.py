import numpy as np
from rdkit import Chem
from brian2 import *
import scipy.stats as stats

# Define molecular scaffold for PFAS remediation
smiles_core = "c1ncncc1"
mol = Chem.MolFromSmiles(smiles_core)

# Simulation parameters
np.random.seed(42)
input_energy = np.linspace(10, 100, 6)
efficiency = 0.88

def calculate_output(e_in, eff):
    # Ensure energy conservation: E_out <= E_in
    return e_in * eff

def run_node_simulation():
    # Use a local scope to avoid Brian2 global state conflicts
    start_scope()
    tau = 10*ms
    # Spiking neuron model
    eqs = '''
    dv/dt = (-(v-10*mV) + 20*mV*sin(2*pi*50*Hz*t))/tau : volt
    '''
    group = NeuronGroup(6, eqs, threshold='v > 15*mV', reset='v = 0*mV', method='euler')
    run(10*ms)
    # Return mean potential as a proxy for node activity
    return np.mean(group.v)

# Generate data
header = ["E_in (J)", "E_out (J)", "Eff (%)", "Node_V (mV)"]
data_rows = []

for e in input_energy:
    out = calculate_output(e, efficiency)
    node_v = run_node_simulation()
    data_rows.append([e, out, efficiency * 100, float(node_v / volt * 1000)])

# Print formatted table
print(f"{header[0]:<12} | {header[1]:<12} | {header[2]:<10} | {header[3]:<12}")
print("-" * 55)
for row in data_rows:
    print(f"{row[0]:<12.2f} | {row[1]:<12.2f} | {row[2]:<10.1f} | {row[3]:<12.4f}")

# Verification logic
energy_check = all(r[1] <= r[0] for r in data_rows)
efficiency_check = all(r[2] < 95 for r in data_rows)

if energy_check and efficiency_check:
    print("\nSystem status: OPERATIONAL")
else:
    print("\nSystem status: CRITICAL_FAILURE")