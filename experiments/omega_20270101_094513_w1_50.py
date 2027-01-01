import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Physical parameters
efficiency = 0.92
input_energy_joules = np.linspace(1e-12, 1e-11, 6)

def calculate_output(e_in):
    return e_in * efficiency

def run_simulation(input_val):
    start_scope()
    tau = 10 * ms
    # Dynamics: dv/dt = (-(v + 70*mV) + (input_val/joule)*1e9*mV) / tau
    eqs = 'dv/dt = (-(v + 70*mV) + (input_val/joule)*1e9*mV) / tau : volt'
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.v = -70 * mV
    M = StateMonitor(G, 'v', record=True)
    run(10 * ms)
    return float(np.mean(M.v[0]) / volt)

# Molecular properties
interface_smiles = "CC(=O)NC1=CC=C(C=C1)O"
mol = Chem.MolFromSmiles(interface_smiles)
mw = Descriptors.MolWt(mol)

# Header for output
print(f"{'E_in':<15} | {'E_out':<15} | {'Eff':<8} | {'MW':<10} | {'Mean_V':<10}")
print("-" * 70)

results = []
for e in input_energy_joules:
    e_out = calculate_output(e)
    neuron_state = run_simulation(e)
    results.append((e, e_out, efficiency, mw, neuron_state))
    
    # Print table rows
    print(f"{e:<15.2e} | {e_out:<15.2e} | {efficiency:<8.2f} | {mw:<10.2f} | {neuron_state:<10.4f}")

# Energy conservation validation
for row in results:
    e_in, e_out, eff, _, _ = row
    if not (e_out <= e_in):
        raise ValueError("Energy conservation violation")
    if not (eff < 0.95):
        raise ValueError("Efficiency threshold violation")

print("-" * 70)
print(f"Simulation complete. Processed {len(results)} energy states.")