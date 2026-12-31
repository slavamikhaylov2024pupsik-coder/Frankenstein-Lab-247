import numpy as np
from brian2 import *

# Define the physical constraints of the Kagome-Fe lattice switch
# Energy barrier (E_b) for spin flip in eV, Efficiency (eta) < 0.95
def calculate_system_dynamics(v_input, alkaloid_mod):
    e_in = v_input * 1.602e-19  # Joules
    eta = 0.92
    e_out = e_in * eta
    # Magnetic threshold based on D2 research
    threshold = np.tanh(v_input * alkaloid_mod)
    return e_out, threshold

# Spiking Neural Arch (LIF) to interface with the lattice
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v-10*mV) + (input_current)*ohm)/tau : volt
input_current : amp
'''
group = NeuronGroup(10, eqs, threshold='v > 15*mV', reset='v = 0*mV')

# Numerical sweep of the system state
# Header for the table
print(f"{'V_in':<10} | {'Alk_Mod':<10} | {'E_out_J':<15} | {'Threshold':<10}")
print("-" * 55)

# Simulation loop generating 6 rows of data
for i in range(1, 7):
    v_in = float(i) * 0.5
    alk_mod = 0.1 * float(i)
    energy, state = calculate_system_dynamics(v_in, alk_mod)
    
    # Print formatted table rows
    print(f"{v_in:<10.1f} | {alk_mod:<10.2f} | {energy:<15.2e} | {state:<10.4f}")

# SMILES representation of the neuro-active ligand for the interface
# Scopolamine: C17H21NO4
scopolamine_smiles = "CN1[C@H]2CC[C@@H]1[C@H]([C@@H]2OC(=O)[C@H](CO)C3=CC=CC=C3)O"
print(f"\nTarget Molecule SMILES: {scopolamine_smiles}")
print(f"System Efficiency: {0.92*100:.1f}%")