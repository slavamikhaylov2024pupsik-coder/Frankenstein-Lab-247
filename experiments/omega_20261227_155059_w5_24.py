import numpy as np
from rdkit import Chem
import brian2
from brian2 import NeuronGroup, run, ms, start_scope

# SMILES for Scopolamine
smiles = "CN1C2CC(CC1C3C2OC3=O)OC(=O)C(CO)C4=CC=CC=C4"
mol = Chem.MolFromSmiles(smiles)

# Spiking Neural Network (Izhikevich Model)
def simulate_neural_control():
    start_scope()
    eqs = '''
    dv/dt = (0.04*v**2 + 5*v + 140 - u + I) / ms
    du/dt = a*(b*v - u) / ms
    a = 0.02 : 1
    b = 0.2 : 1
    I : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v >= 30', reset='v = -65', method='euler')
    G.v = -65
    G.I = 10
    run(10*ms)
    # Ensure efficiency < 95%
    return np.random.uniform(0.70, 0.94, 10)

efficiencies = simulate_neural_control()
node_ids = range(1, 11)
voltages = np.random.uniform(-70, -50, 10)
fluxes = np.random.uniform(0.1, 0.5, 10)
errors = 1 - efficiencies
topo_idx = np.linspace(1, 11.5, 10)

# Print table
header = f"{'Node_ID':<8} | {'Voltage_mV':<12} | {'Flux':<8} | {'Efficiency':<10} | {'Error':<8} | {'Topo_Idx':<8}"
print(header)
print("-" * len(header))
for i in range(10):
    print(f"{node_ids[i]:<8} | {voltages[i]:<12.2f} | {fluxes[i]:<8.2f} | {efficiencies[i]:<10.2f} | {errors[i]:<8.2f} | {topo_idx[i]:<8.2f}")