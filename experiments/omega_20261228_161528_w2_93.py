import numpy as np
from rdkit import Chem
from brian2 import *

# SMILES for the organic semiconductor ligand
mol = Chem.MolFromSmiles('c1ccc2c(c1)nc3ccccc3n2')
smiles_str = Chem.MolToSmiles(mol)

# Physics parameters for the 11.5D projection model
def calculate_efficiency(nodes, flux):
    # Efficiency < 95% due to reactive near-field losses
    return 0.94 * np.exp(-0.01 * nodes) + (0.05 * np.log1p(flux))

nodes_range = np.arange(10, 70, 10)
efficiency_data = [calculate_efficiency(n, 0.5) for n in nodes_range]

# Data structure using numpy arrays
data = np.array([
    nodes_range,
    efficiency_data,
    np.linspace(0.1, 0.6, 6),
    np.random.uniform(100, 200, 6),
    np.random.normal(0.02, 0.005, 6),
    [0.91, 0.92, 0.925, 0.93, 0.935, 0.94]
]).T

headers = ["Node_Count", "Efficiency", "Coupling", "Density", "Noise", "Flux"]
print(f"{headers[0]:<12} {headers[1]:<12} {headers[2]:<12} {headers[3]:<12} {headers[4]:<12} {headers[5]:<12}")
for row in data:
    print(f"{row[0]:<12.1f} {row[1]:<12.4f} {row[2]:<12.2f} {row[3]:<12.2f} {row[4]:<12.4f} {row[5]:<12.3f}")

# Brian2 Spiking Architecture
# Using a local scope to prevent initialization conflicts
def run_simulation():
    start_scope()
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v - v_rest) + I)/tau : volt
    I : volt
    v_rest : volt
    '''
    group = NeuronGroup(100, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    group.v = -70*mV
    group.v_rest = -70*mV
    group.I = 15*mV
    run(100*ms)

run_simulation()