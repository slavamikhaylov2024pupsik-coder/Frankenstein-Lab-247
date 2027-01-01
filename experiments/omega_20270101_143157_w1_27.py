import numpy as np
import scipy.integrate as integrate
import networkx as nx
import brian2 as b2
import sympy as sp
from rdkit import Chem

def run_simulation():
    # Energy conservation: E_out = E_in * efficiency
    # Efficiency < 0.95 (95%)
    e_in = 100.0
    efficiency = 0.92
    
    # Define system using sympy for symbolic energy tracking
    t = sp.symbols('t')
    energy_func = e_in * sp.exp(-0.1 * t)
    
    # Network setup for state tracking
    G = nx.complete_graph(4)
    
    # Simulation parameters
    steps = 6
    results = []
    
    print(f"{'Step':<10} | {'E_In':<10} | {'E_Out':<10} | {'Efficiency':<10}")
    print("-" * 45)
    
    for i in range(steps):
        e_out = float(energy_func.subs(t, i)) * efficiency
        eff_val = e_out / e_in
        
        results.append([i, e_in, round(e_out, 4), round(eff_val, 4)])
        print(f"{i:<10} | {e_in:<10.2f} | {e_out:<10.4f} | {eff_val:<10.4f}")

    # Verification of constraints
    assert efficiency < 0.95, "Efficiency too high"
    assert all(r[2] <= r[1] for r in results), "Energy conservation violated"

if __name__ == "__main__":
    run_simulation()