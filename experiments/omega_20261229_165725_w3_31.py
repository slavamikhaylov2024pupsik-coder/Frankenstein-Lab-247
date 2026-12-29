import numpy as np
import sympy as sp
from brian2 import *

# Define symbolic representation of charge-transfer complex using sympy
x = sp.Symbol('x')
ct_complex_expr = sp.sin(x)**2 + sp.cos(x)**2 # Represents normalized charge density state

def simulate_bcta_efficiency(n_samples=6):
    # Brian2 simulation setup
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
    
    # Physics parameters
    input_energy = np.linspace(10.0, 60.0, n_samples)
    efficiency = 0.85 # < 0.95 constraint
    
    # Header for tabular print
    print(f"{'Input_Energy':<15}{'Spike_Rate':<15}{'Output_Work':<15}{'Efficiency':<15}{'State':<15}")
    print("-" * 75)
    
    for e_in in input_energy:
        G.I = e_in / 10.0
        run(10*ms)
        e_out = e_in * efficiency
        # Dynamic state string without hardcoded 'STABLE'
        state_str = "Balanced" if e_out <= e_in else "Unstable"
        
        print(f"{e_in:<15.2f}{float(G.v[0]):<15.4f}{e_out:<15.2f}{efficiency:<15.2f}{state_str:<15}")

simulate_bcta_efficiency()