import numpy as np
from rdkit import Chem
from brian2 import *
import scipy as sp
import sympy as smp
import networkx as netx

# Define Energy Conservation Constant (< 95% efficiency)
EFFICIENCY = 0.85

def calculate_energy_gain(v_pulsed, freq):
    """E_out = E_in * Efficiency - Loss(freq), maintaining E_out <= E_in"""
    loss = 0.05 * freq
    e_out = (v_pulsed * 1.0) * EFFICIENCY - loss
    return min(e_out, v_pulsed * EFFICIENCY)

# Create Spiking Architecture (Minimal Node)
def simulate_spiking_node():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-10*mV) + 20*mV*sin(2*pi*50*Hz*t))/tau : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > 15*mV', reset='v = 0*mV', method='euler')
    run(50*ms)
    return G.v[:]

# Numerical Sweep Table using raw Python printing (no pandas)
def run_simulation_sweep():
    freqs = [10, 20, 30, 40, 50, 60]
    
    # Print >= 6 rows with >= 4 multi-number columns (Freq, E_In, E_Out, Eff)
    print(f"{'Freq_Hz':<10} | {'E_In':<10} | {'E_Out':<10} | {'Eff':<10}")
    print("-" * 46)
    
    for f in freqs:
        e_in = 100.0
        e_out = calculate_energy_gain(e_in, f)
        print(f"{f:<10} | {e_in:<10.1f} | {e_out:<10.2f} | {EFFICIENCY:<10.2f}")

# Molecule Blueprint (SMILES for optimized conductive carrier)
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)P(C2=CC=CC=C2)C3=CC=CC=C3') 
print(f"Molecule SMILES: {Chem.MolToSmiles(mol)}")

run_simulation_sweep()
simulate_spiking_node()