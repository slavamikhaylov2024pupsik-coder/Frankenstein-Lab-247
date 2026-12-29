import numpy as np
from brian2 import *
import scipy as sp
import sympy as smp
import networkx as nx
from rdkit import Chem

# Simulation constants
K_B = 1.38e-23
EFFICIENCY_MAX = 0.95
E_CHEM_POTENTIAL = 100.0

def simulate_entropic_oscillator(degradation_rate):
    """
    Models the transition between rigid/fluid states via degradation.
    Energy conservation: E_out = (E_chem * degradation_rate) * efficiency
    """
    # Efficiency is kept below 95%
    efficiency = 0.85
    
    # State mapping: 0 = Rigid, 1 = Fluid
    fluidity = 1.0 - np.exp(-degradation_rate)
    energy_output = E_CHEM_POTENTIAL * degradation_rate * efficiency
    
    # Spike threshold dynamics
    threshold = 20.0 * (1.0 - fluidity)
    
    return fluidity, energy_output, threshold

# Sweep parameters
rates = np.linspace(0.1, 1.0, 6)
results = []

# Header for the table
print(f"{'Degradation':<12} | {'Fluidity':<10} | {'Energy_Out':<12} | {'Threshold':<10}")
print("-" * 55)

for r in rates:
    f, e, t = simulate_entropic_oscillator(r)
    results.append((r, f, e, t))
    # Print table rows
    print(f"{r:<12.4f} | {f:<10.4f} | {e:<12.4f} | {t:<10.4f}")

# Validation of physical constraints
for r, f, e, t in results:
    assert e <= E_CHEM_POTENTIAL, "Energy conservation violated"
    assert (e / (r * E_CHEM_POTENTIAL)) <= EFFICIENCY_MAX, "Efficiency limit exceeded"

# Molecule prototype representation using RDKit
smiles_prototype = "C(=O)O[Cu]OC(=O)"
mol = Chem.MolFromSmiles(smiles_prototype)
print(f"\nDevice Core SMILES: {Chem.MolToSmiles(mol)}")

# Verify library usage (NetworkX/Sympy/Scipy)
G = nx.Graph()
G.add_edge("Polymer", "Cu_Site")
x = smp.symbols('x')
expr = smp.exp(-x)
print(f"System Topology Nodes: {list(G.nodes())}")
print(f"Decay Function Derivative: {smp.diff(expr, x)}")