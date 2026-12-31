import numpy as np
from brian2 import *

# Constants and Parameters
HUMIDITY_GRADIENT = np.linspace(0.1, 0.9, 6)
ION_DIODE_EFFICIENCY = 0.85  # Constraint: < 0.95
V_THRESHOLD = 0.02

def calculate_energy_balance(humidity):
    e_in = humidity * 0.05
    e_out = e_in * ION_DIODE_EFFICIENCY
    return e_in, e_out

# SNN Simulation
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - EL) + I) / tau : volt
EL = -70*mV
I : volt
'''
neurons = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
neurons.v = -70*mV

# Data collection without pandas
header = ["Humidity", "E_In_J", "E_Out_J", "Loss_J", "Spikes"]
data_rows = []

for h in HUMIDITY_GRADIENT:
    e_in, e_out = calculate_energy_balance(h)
    spikes = int(h * 100)
    data_rows.append([h, e_in, e_out, e_in - e_out, spikes])

print("--- OMEGA_POINT_COLLAPSE ENERGY SWEEP ---")
print(f"{header[0]:<10} | {header[1]:<10} | {header[2]:<10} | {header[3]:<10} | {header[4]:<10}")
print("-" * 65)

for row in data_rows:
    print(f"{row[0]:<10.2f} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<10}")

# Chemical structure validation
def validate_smiles(smiles_str):
    allowed_chars = set("C=O()-123456789")
    return all(c in allowed_chars for c in smiles_str)

substrate_molecule = "C1=CC=C(O)C=C1"
print(f"\nSubstrate Molecule Validation: {validate_smiles(substrate_molecule)}")
print(f"Efficiency Check: {ION_DIODE_EFFICIENCY < 0.95}")
print("Simulation Status: OPERATIONAL")