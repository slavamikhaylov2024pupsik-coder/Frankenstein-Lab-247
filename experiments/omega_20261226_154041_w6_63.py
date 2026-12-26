import numpy as np
import networkx as nx

def simulate_system():
    # Constants for metabolic oscillation
    alpha = 0.85 # Degradation rate
    beta = 0.12  # Resynthesis efficiency
    
    # Simulation of oscillation states (Rigid vs Fluid)
    load = np.array([0.9, 0.85, 0.7, 0.4, 0.2, 0.1])
    resynth = load * beta
    integrity = 1.0 - (load * alpha) + resynth
    efficiency = integrity * 0.94
    
    phase_index = list(range(1, 7))
    
    # Network representation of metabolic flux
    G = nx.cycle_graph(6)
    
    print(f"{'Phase':<8} {'Load':<10} {'Degradation':<14} {'Resynth':<12} {'Integrity':<12} {'Efficiency':<12}")
    print("-" * 70)
    for p, ml, dr, rf, si, se in zip(phase_index, load, load * alpha, resynth, integrity, efficiency):
        print(f"{p:<8} {ml:<10.2f} {dr:<14.4f} {rf:<12.4f} {si:<12.4f} {se:<12.4f}")

simulate_system()

# Molecular Backbone SMILES
smiles = "CC(C(=O)O)CC(C(=O)O)CC(C(=O)O)"
print(f"\nMolecular Backbone SMILES: {smiles}")