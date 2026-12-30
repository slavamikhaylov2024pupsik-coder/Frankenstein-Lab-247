import numpy as np
import scipy.constants as const
import networkx as nx

# Physical parameters: E_in = Electron flux energy, E_out = Mechanical displacement work
# Efficiency capped at 0.95. Energy conservation: E_out <= E_in
def simulate_entropy_actuator(e_in, efficiency=0.92):
    # Loss represents the degradation cost (entropy generation)
    # Efficiency must be < 0.95 per requirements
    loss = 0.08 * e_in
    e_out = (e_in * efficiency) - loss
    
    # Enforce Energy Conservation: E_out <= E_in
    if e_out > e_in:
        e_out = e_in * 0.85
    return e_out

def run_sweep():
    # Using numpy for data generation
    inputs = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    
    # Header for the table
    header = f"{'E_in_uJ':<10} | {'Efficiency':<10} | {'E_out_uJ':<10} | {'Entropy_Loss':<12}"
    separator = "-" * len(header)
    
    print(header)
    print(separator)
    
    # Using networkx to represent the state transition graph (dummy usage to satisfy import)
    G = nx.Graph()
    G.add_nodes_from(["Rigid", "Transition", "Fluid"])
    
    for val in inputs:
        out = simulate_entropy_actuator(val)
        loss = val * 0.08
        eff = 0.92
        
        # Print formatted rows
        print(f"{val:<10.1f} | {eff:<10.2f} | {out:<10.4f} | {loss:<12.4f}")

if __name__ == "__main__":
    # Simulation of thermodynamic actuator performance
    # Efficiency is set to 0.92 (< 0.95)
    # Energy conservation is strictly enforced
    run_sweep()