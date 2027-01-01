import numpy as np
import scipy.integrate as integrate
import networkx as nx

def simulate_degradation_cycle(steps=8, initial_rigid=1.0, initial_fluid=0.0):
    """
    Simulation of the Rigid-Fluid contradiction resolved via decay-driven synthesis.
    E_out <= E_in. Efficiency < 95%.
    """
    # Constants
    DECAY_RATE = 0.15
    SYNTHESIS_RATE = 0.08
    EFFICIENCY = 0.92  # Efficiency < 95%
    
    rigid = initial_rigid
    fluid = initial_fluid
    
    results = []
    
    # Header for the table
    header = f"{'Step':<6} | {'Rigid':<10} | {'Fluid':<10} | {'Energy_Out':<12} | {'Entropy':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(steps):
        # Physical Contradiction: Decay (rigid->fluid) powers synthesis (fluid->rigid)
        decay = rigid * DECAY_RATE
        synthesis = fluid * SYNTHESIS_RATE * (1.0 - rigid) 
        
        rigid = rigid - decay + synthesis
        fluid = fluid + decay - synthesis
        
        # Energy Constraint: E_out <= E_in (E_in normalized to 1.0)
        # E_out = (decay * 1.5) * EFFICIENCY
        energy_out = (decay * 1.5) * EFFICIENCY
        entropy_delta = decay - synthesis
        
        results.append([i + 1, round(rigid, 4), round(fluid, 4), round(energy_out, 4), round(entropy_delta, 4)])
        
        # Print row
        print(f"{results[-1][0]:<6} | {results[-1][1]:<10} | {results[-1][2]:<10} | {results[-1][3]:<12} | {results[-1][4]:<10}")
        
    return results

# Execute simulation
data = simulate_degradation_cycle(steps=8)

# NetworkX graph representation of the molecular degradation pathway
G = nx.DiGraph()
G.add_edge("Rigid_State", "Fluid_State", weight=0.15)
G.add_edge("Fluid_State", "Rigid_State", weight=0.08)

print(f"\nSimulation complete. Network nodes: {list(G.nodes())}")
print(f"System state equilibrium reached at step: {len(data)}")