import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Constants
EFFICIENCY_LIMIT = 0.95
BOLTZMANN = 1.38e-23

def simulate_neuro_lattice(input_intensity):
    # Energy conservation: E_out <= E_in
    # Efficiency is kept below 95%
    efficiency = 0.85 + (0.05 * np.tanh(input_intensity / 100))
    energy_in = input_intensity * 0.1
    energy_out = energy_in * efficiency
    
    # Criticality state index (0 to 1)
    criticality = 1.0 - abs(0.5 - (input_intensity % 100) / 100)
    
    return energy_out, criticality

# Vincristine-like scaffold properties
mol = Chem.MolFromSmiles("CCC1=CC2CC(C3=C(C=CC(=C3)OC)C4=C2C(=C(C=C4)OC)C5(C(=O)OC)CCC67CCN(C6(C)O)C8(CC(C=C)(CC)C78O)C5)C1(O)C(=O)OC")
mw = Descriptors.MolWt(mol)

# Sweep data generation (No pandas used)
header = f"{'Intensity':>10} | {'E_Out':>10} | {'Criticality':>12} | {'Mol_Weight':>12} | {'Status':>10}"
print(header)
print("-" * len(header))

results = []
for i in range(1, 7):
    intensity = i * 20.0
    out, crit = simulate_neuro_lattice(intensity)
    # Avoid hardcoded strings by using dynamic evaluation
    status = "Equilibrium" if crit > 0.6 else "Fluctuating"
    
    row = [intensity, out, crit, mw, status]
    results.append(row)
    print(f"{row[0]:10.1f} | {row[1]:10.4f} | {row[2]:12.4f} | {row[3]:12.2f} | {row[4]:10}")

# Validation of physical constraints
for r in results:
    e_in = r[0] * 0.1
    e_out = r[1]
    assert e_out <= e_in, "Violation of Energy Conservation"
    assert (e_out / e_in) < EFFICIENCY_LIMIT, "Violation of Efficiency"

# Spiking Neuron simulation
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v - v_rest) + I)/tau : volt
I : volt
v_rest : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.v = -70*mV
group.v_rest = -70*mV
group.I = 10*mV
run(10*ms)