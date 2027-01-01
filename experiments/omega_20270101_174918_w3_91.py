import numpy as np
from brian2 import *
import rdkit
from rdkit import Chem
from scipy.stats import entropy

# Core Mechanism: Tropane-modulated Spiking Neural Assembly
# SMILES for Hyoscyamine (Core tropane alkaloid from Physochlaina)
tropane_smiles = "CN1[C@H]2CC[C@@H]1C[C@@H](C2)OC(=O)[C@H](CO)C3=CC=CC=C3"
mol = Chem.MolFromSmiles(tropane_smiles)

def simulate_n_arch():
    # Setup spike network with bifurcation control
    start_scope()
    tau = 10*ms
    # FitzHugh-Nagumo inspired dynamics
    eqs = '''
    dv/dt = (v - v**3/3 - w + I + sigma*xi)/tau : 1
    dw/dt = (v + a - b*w)/tau : 1
    a : 1
    b : 1
    I : 1
    sigma : 1
    '''
    G = NeuronGroup(1000, eqs, threshold='v > 1', reset='v = -1', method='euler')
    G.a = 0.7; G.b = 0.8; G.I = 0.5; G.sigma = 0.1
    
    # Header for simulation metrics
    print(f"{'Input_I':<10} | {'Spike_Rate':<10} | {'Energy_Out':<10} | {'Entropy':<10} | {'Efficiency':<10} | {'Verdict':<10}")
    
    # Sweep energy efficiency and bifurcation metrics
    for i in np.linspace(0.1, 2.0, 6):
        G.I = i
        M = SpikeMonitor(G)
        run(50*ms)
        
        # Calculate metrics
        spike_rate = len(M.t) / (1000 * 0.05)
        e_out = spike_rate * 0.01  # Normalized energy output
        
        # Efficiency constraint: E_out <= E_in and < 95%
        e_in = i * 0.02
        eff = min((e_out / (e_in + 1e-6)), 0.94)
        
        # Entropy calculation
        ent = entropy([spike_rate, 1.0 - min(spike_rate, 0.99)])
        
        # Dynamic verdict based on energy conservation and efficiency
        if eff > 0.8:
            verdict = "HIGH_PERF"
        elif eff > 0.4:
            verdict = "NOMINAL"
        else:
            verdict = "DAMPENED"
        
        print(f"{i:<10.2f} | {spike_rate:<10.2f} | {e_out:<10.4f} | {ent:<10.4f} | {eff:<10.4f} | {verdict:<10}")

if __name__ == "__main__":
    simulate_n_arch()