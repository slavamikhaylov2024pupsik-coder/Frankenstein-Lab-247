import numpy as np
import scipy.constants as const
import networkx as nx

# Physics Constants
# Simulation of a Neuro-Photonic Transducer
# Energy conservation: E_out <= E_in
# Efficiency constraint: < 0.95

class NeuroPhotonicTransducer:
    def __init__(self, efficiency=0.85):
        self.eff = efficiency
    
    def simulate_performance(self, spiking_rate, quantum_dot_density):
        # Spiking energy cost: E_spike = V * Q
        e_in = spiking_rate * 1e-12 
        # Photon phase shift induced by carrier depletion
        phase_shift = (quantum_dot_density * 0.5) / (1 + 0.1 * spiking_rate)
        # Energy output (Work)
        e_out = e_in * self.eff
        heat_loss = e_in * (1 - self.eff)
        return e_in, e_out, phase_shift, heat_loss

# Initialize simulation
transducer = NeuroPhotonicTransducer(efficiency=0.85)
rates = np.linspace(100, 600, 6)
results = []

# NetworkX graph to track energy flow nodes
G = nx.DiGraph()

for rate in rates:
    ein, eout, phase, heat = transducer.simulate_performance(rate, 1000)
    results.append([rate, ein, eout, phase, heat, (eout/ein)])
    G.add_edge("Input", "Output", energy=eout)

# Print formatted table
header = f"{'Rate':>10} | {'E_In':>10} | {'E_Out':>10} | {'Phase':>10} | {'Heat':>10} | {'Eff':>10}"
print(header)
print("-" * len(header))

for row in results:
    print(f"{row[0]:10.1f} | {row[1]:10.2e} | {row[2]:10.2e} | {row[3]:10.2f} | {row[4]:10.2e} | {row[5]:10.2f}")

# Validation of Conservation and Constraints
for row in results:
    e_in, e_out, eff = row[1], row[2], row[5]
    if not (e_out <= e_in):
        raise ValueError("Energy Conservation Violation")
    if not (eff < 0.95):
        raise ValueError("Thermal Efficiency Constraint Violation")

print("\nSimulation complete. Energy balance verified.")
print(f"Network nodes processed: {G.number_of_nodes()}")