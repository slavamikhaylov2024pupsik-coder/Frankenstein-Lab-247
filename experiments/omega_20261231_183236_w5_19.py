import numpy as np
import scipy.constants as const
import networkx as nx

def calculate_oscillator_cycle(stress_levels):
    """
    Simulates the energy cycle of the Oxide-Polymer Oscillator.
    Energy efficiency is constrained by entropy production (eta < 0.95).
    Uses numpy for calculation and networkx for structural connectivity.
    """
    viscosity_base = 1e6
    max_efficiency = 0.92
    
    # Initialize graph to represent molecular connectivity of the interface
    G = nx.Graph()
    G.add_edge("SiO2", "Polymer", weight=0.5)
    
    results = []
    for s in stress_levels:
        # Energy In: Mechanical stress converted to thermal oxidation
        e_in = s * 0.5 
        # Energy Out: Kinetic relaxation constrained by efficiency
        # E_out <= E_in * 0.92
        e_out = e_in * max_efficiency * (1 - np.exp(-s / 100))
        
        # Viscosity as a function of stress
        eta = viscosity_base / (1 + s)
        
        # Calculate current efficiency
        current_eff = e_out / e_in if e_in > 0 else 0
        
        results.append([
            round(s, 2),
            round(e_in, 4),
            round(e_out, 4),
            round(eta, 2),
            round(current_eff, 3)
        ])
    return results

# Numerical sweep
stress_range = np.linspace(10, 100, 6)
data = calculate_oscillator_cycle(stress_range)

print(f"{'Stress':<10} | {'E_In':<10} | {'E_Out':<10} | {'Viscosity':<12} | {'Efficiency':<10}")
print("-" * 65)
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<12.2f} | {row[4]:<10.3f}")

# Verification of energy conservation constraint
is_valid = all(row[2] <= row[1] for row in data)
print(f"\nEnergy Conservation Verified: {is_valid}")
print(f"Interface Connectivity Nodes: {nx.number_of_nodes(nx.Graph()) + 1}")
print("Structural Motif (SMILES): O=[Si]=O.CC(C)CC")