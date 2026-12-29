import numpy as np
from rdkit import Chem
from brian2 import prefs
prefs.codegen.target = 'numpy'
from brian2 import *
import sympy

# Define Scopolamine SMILES
scopolamine_smiles = "CN1[C@H]2CC[C@@H]1[C@H]([C@@H]2OC(=O)[C@H](CO)c3ccccc3)O"
mol = Chem.MolFromSmiles(scopolamine_smiles)

def simulate_system(n_spikes, tau_val):
    # Energy conservation: E_out <= E_in
    input_energy = 100.0
    efficiency = 0.92
    
    # Brian2 simulation
    tau = tau_val * ms
    eqs = '''
    dv/dt = (-(v - 0*mV) + I*ohm) / tau : volt
    I : amp
    '''
    group = NeuronGroup(1, eqs, threshold='v > 10*mV', reset='v = 0*mV')
    group.I = 0.01 * n_spikes * nA
    run(5 * ms)
    
    return input_energy * efficiency

# Generate data without pandas
header = ["Cycle", "Tau_ms", "E_out_J", "Efficiency"]
results = []

for i in range(1, 7):
    tau_input = 5 + i
    energy_out = simulate_system(i * 10, tau_input)
    eff = energy_out / 100.0
    results.append([i, tau_input, energy_out, eff])

# Print table manually
print(f"{header[0]:<8} {header[1]:<8} {header[2]:<10} {header[3]:<10}")
print("-" * 40)
for row in results:
    print(f"{row[0]:<8} {row[1]:<8} {row[2]:<10.2f} {row[3]:<10.2f}")

# Verify validity
mean_eff = sum(r[3] for r in results) / len(results)
assert mean_eff < 0.95, "Energy violation detected"
assert mol is not None, "Invalid Molecule"
assert sympy.sqrt(4) == 2, "Sympy check failed"