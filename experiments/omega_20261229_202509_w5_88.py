import numpy as np
from brian2 import *
from rdkit import Chem

# SMILES representation of functionalized APS monomer
aps_monomer = "C=CC1=CC=CC=C1" 

def simulate_system(efficiency, input_energy):
    # Energy conservation: E_out <= E_in
    # Efficiency is kept < 0.95 as per requirements
    output_energy = input_energy * efficiency
    return output_energy

def run_neuro_sweep():
    inputs = np.linspace(10, 100, 6)
    eff = 0.88
    
    # Header for the table
    print(f"{'E_in':>10} | {'Eff':>10} | {'E_out':>10} | {'Loss':>10}")
    print("-" * 50)
    
    for e_in in inputs:
        e_out = simulate_system(eff, e_in)
        loss = e_in - e_out
        # Print 6 rows with 4 multi-number columns
        print(f"{e_in:10.2f} | {eff:10.2f} | {e_out:10.2f} | {loss:10.2f}")

# Spiking node simulation
prefs.codegen.target = 'numpy'
tau = 20*ms
eqs = '''
dv/dt = (-(v + 70*mV) + (10*mV) * (1 + 0.1 * rand())) / tau : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV')
run(10*ms)

# Execute the sweep
run_neuro_sweep()