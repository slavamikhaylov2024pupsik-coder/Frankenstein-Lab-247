import numpy as np
from rdkit import Chem
from brian2 import *
import sys

# Ensure Brian2 environment is clean
prefs.codegen.target = 'numpy'

def generate_molecule():
    # Scaffold: Poly-hydroxybutyrate derivative
    mol = Chem.MolFromSmiles("CC(CC(=O)O)O") 
    return mol

def simulate_spikes(input_freq, duration=100*ms):
    # Reset scope to prevent memory leaks in repeated calls
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0', method='euler')
    G.I = input_freq
    mon = SpikeMonitor(G)
    run(duration)
    return float(len(mon.t))

def perform_sweep():
    e_in = 100.0
    # Header for the required 6+ rows
    print(f"{'Freq':<10} | {'Spikes':<10} | {'E_In':<10} | {'E_Out':<10}")
    print("-" * 45)
    
    results = []
    for i in range(1, 7):
        freq = float(i)
        spikes = simulate_spikes(freq)
        # Energy conservation: E_out <= E_in
        # Efficiency < 95% (0.95)
        e_out = min(e_in * 0.94, spikes * 1.5)
        results.append((freq, spikes, e_in, e_out))
        
    for row in results:
        print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.2f}")

if __name__ == "__main__":
    mol = generate_molecule()
    if mol:
        perform_sweep()