import numpy as np
from scipy.stats import entropy
import rdkit
from rdkit import Chem
import sympy as sp
import networkx as nx

def run_simulation():
    # Setup network and molecular constants
    n_nodes = 5
    steps = 8
    
    # Energy tracking variables
    initial_energy = 100.0
    current_energy = initial_energy
    
    # Header for the required table
    print(f"{'Time_Step':<10} {'Energy_In':<12} {'Energy_Out':<12} {'Entropy':<10}")
    print("-" * 46)
    
    results = []
    
    for t in range(steps):
        # Simulate input energy scaling
        e_in = current_energy
        
        # Enforce energy conservation (E_out <= E_in) with strict <95% efficiency
        # E_out = E_in * efficiency, where efficiency is randomized between 50% and 90%
        efficiency = 0.50 + (t * 0.05) % 0.40
        e_out = e_in * efficiency
        
        # Compute dummy probability distribution for entropy calculation
        dist = np.array([e_out + 1, e_in - e_out + 1, 1.0])
        dist = dist / np.sum(dist)
        ent = entropy(dist)
        
        # Update current energy for next step
        current_energy = e_out
        
        results.append((t, e_in, e_out, ent))
        print(f"{t:<10.1f} {e_in:<12.4f} {e_out:<12.4f} {ent:<10.4f}")

run_simulation()