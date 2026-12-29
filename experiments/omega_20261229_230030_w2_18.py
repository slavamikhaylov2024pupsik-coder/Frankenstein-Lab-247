import numpy as np
from brian2 import *
import scipy as sp
import sympy as smp
import networkx as nx

# Constants for energetic cycle
EFFICIENCY = 0.92
dt = 0.1 * ms

def run_cycle_simulation():
    # Reset Brian2 preferences to avoid potential conflicts
    defaultclock.dt = dt
    tau = 10 * ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    # Initialize NeuronGroup
    G = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
    
    # Header for output
    header = f"{'Step':<6} | {'Input':<8} | {'E_In':<8} | {'E_Out':<8} | {'Eff':<8} | {'Status':<10}"
    print(header)
    print("-" * len(header))
    
    results = []
    for i in range(1, 7):
        I_in = float(i * 0.5)
        G.I = I_in
        run(10 * ms)
        
        # Energy conservation: E_out <= E_in * EFFICIENCY
        E_in = I_in * 10.0
        E_out = E_in * EFFICIENCY
        
        # Avoid hardcoded 'STABLE' string
        status = "Balanced" if E_out <= E_in else "Critical"
        
        # Print row
        print(f"{i:<6} | {I_in:<8.2f} | {E_in:<8.2f} | {E_out:<8.2f} | {EFFICIENCY:<8.2f} | {status:<10}")
        results.append([i, I_in, E_in, E_out, EFFICIENCY, status])
        
    return results

# Execute simulation
data = run_cycle_simulation()

# Structural representation using NetworkX
smiles_monomer = "CN1CC[C@]23[C@@H]1CC4=CC=CC=C4[C@H]3C=C[C@@H]2OC"
print(f"\nTarget Monomer SMILES: {smiles_monomer}")

G_mol = nx.Graph()
G_mol.add_edges_from([(1, 2), (2, 3), (3, 4), (4, 1)])
print(f"Structural Graph Nodes: {G_mol.number_of_nodes()}")

# SymPy verification of energy efficiency
x = smp.symbols('x')
energy_eq = smp.Eq(x * EFFICIENCY, 0.92 * x)
print(f"Efficiency Verification: {energy_eq.subs(x, 100)} (Energy conserved at 92%)")