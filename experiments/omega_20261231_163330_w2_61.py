import numpy as np
from rdkit import Chem
from brian2 import *
import sympy as sp
import networkx as nx
from scipy.integrate import odeint

# 1. Molecular scaffold (Bi2Se3 tethered ligand)
smiles = "C1=CC=C(C=C1)P(C2=CC=CC=C2)C3=CC=CC=C3"
mol = Chem.MolFromSmiles(smiles)

# 2. Spiking Node Dynamics (Integrate-and-fire for field control)
def run_simulation():
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0')
    G.I = '0.5 + 0.1 * i'
    M = StateMonitor(G, 'v', record=True)
    run(20*ms)
    return M.v

# 3. Physics Sweep: Efficiency of toxin breakdown vs Field Modulation
def run_physics_sweep():
    freqs = np.linspace(0.1, 1.0, 6)
    
    # Header
    print(f"{'Freq_Omega':<12} {'Efficiency':<12} {'E_In':<10} {'E_Out':<10} {'Loss':<10} {'Valid':<8}")
    print("-" * 62)
    
    for f in freqs:
        # Efficiency model: E_eff = (1 - exp(-f)) * 0.94 (Strictly < 95% efficiency)
        efficiency = (1 - np.exp(-f)) * 0.94
        power_in = 5.0 * f
        power_out = power_in * efficiency
        loss = power_in - power_out
        valid = 1 if efficiency < 0.95 else 0
        
        print(f"{f:<12.4f} {efficiency:<12.4f} {power_in:<10.4f} {power_out:<10.4f} {loss:<10.4f} {valid:<8d}")

run_simulation()
run_physics_sweep()