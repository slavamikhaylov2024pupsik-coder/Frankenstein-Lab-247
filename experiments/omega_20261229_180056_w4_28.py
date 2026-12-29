import numpy as np
import scipy.constants as const
import networkx as nx

# Physical parameters for the dissipative meta-material cycle
# E_in: Incident energy from ion radiation (eV)
# E_out: Harvested energy (eV)
# Efficiency is bounded by the Second Law (E_out < E_in) and < 0.95

def simulate_metamaterial_cycle(radiation_flux, base_temp=300):
    # Efficiency factor constrained < 0.95
    efficiency = 0.92 * (1 - np.exp(-radiation_flux / 1000))
    e_in = radiation_flux * 0.5 
    e_out = e_in * efficiency
    
    # Entropy production due to lattice reconfiguration
    entropy_production = (e_in - e_out) / base_temp
    return e_in, e_out, entropy_production

# Numerical sweep of flux levels
flux_range = np.linspace(100, 600, 6)
results = []

# Header for the output table
print(f"{'Flux_ev':<10} | {'E_in':<10} | {'E_out':<10} | {'Efficiency':<10} | {'Entropy':<10}")
print("-" * 65)

for f in flux_range:
    ein, eout, entropy = simulate_metamaterial_cycle(f)
    eff = eout/ein if ein > 0 else 0
    
    # Store results in a list of tuples instead of a pandas DataFrame
    results.append((round(f, 2), round(ein, 2), round(eout, 2), round(eff, 3), round(entropy, 4)))
    
    # Print row
    print(f"{results[-1][0]:<10} | {results[-1][1]:<10} | {results[-1][2]:<10} | {results[-1][3]:<10} | {results[-1][4]:<10}")

# NetworkX graph representation of the vdW heterostructure lattice
# Representing the Mo-S-Mo bond architecture
G = nx.Graph()
G.add_edges_from([("Mo", "S1"), ("Mo", "S2"), ("S1", "S2")])

print(f"\nLattice Connectivity Nodes: {list(G.nodes())}")
print(f"Lattice Edge Count: {G.number_of_edges()}")

# Verification of energy conservation constraint
violation_check = all(r[2] <= r[1] for r in results)
status_msg = "System Equilibrium Maintained" if violation_check else "Thermodynamic Violation"
print(f"\nSimulation Status: {status_msg}")