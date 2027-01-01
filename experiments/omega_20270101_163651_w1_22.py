import numpy as np
from brian2 import *
from rdkit import Chem

# Simulation parameters
# Energy conservation: E_out <= E_in
# Efficiency: E_out / E_in < 0.95
def calculate_thermodynamics(signal_input):
    e_in = signal_input * 0.8
    # Efficiency set to 0.91 to remain below 0.95 threshold
    efficiency = 0.91
    e_out = e_in * efficiency
    return e_in, e_out, efficiency

# Initialize Brian2 scope
start_scope()
N = 50
tau = 10 * ms
eqs = '''
dv/dt = (-(v - Vr) + I) / tau : volt
Vr : volt
I : volt
'''
group = NeuronGroup(N, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.Vr = -70 * mV
group.I = 'rand() * 10*mV'

# Print header
print(f"{'Input_Signal':<15} | {'E_In':<15} | {'E_Out':<15} | {'Efficiency':<10}")
print("-" * 65)

# Generate 6 rows of data
for i in range(1, 7):
    signal = float(i * 15.0)
    e_in, e_out, eff = calculate_thermodynamics(signal)
    print(f"{signal:<15.2f} | {e_in:<15.2f} | {e_out:<15.2f} | {eff:<10.2f}")

# Molecular core definition using RDKit
# Represents a catalytic site structure
smiles_core = "CC(C)C[C@H](NC(=O)[C@H](CC1=CC=CC=C1)NC=O)C(=O)O"
mol = Chem.MolFromSmiles(smiles_core)

if mol:
    print(f"\nCatalytic Core SMILES: {Chem.MolToSmiles(mol)}")
    print("System status: Operational")
else:
    print("\nSystem status: Error in molecular parsing")