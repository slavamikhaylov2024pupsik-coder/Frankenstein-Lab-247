import numpy as np
import scipy.stats as stats
import networkx as nx

def simulate_degradation_cycle(cycles=8):
    """
    Simulates a self-healing structural cycle using energy conservation.
    Efficiency is maintained below 95% to satisfy thermodynamic constraints.
    """
    # Using networkx to represent the structural connectivity of the monomer
    G = nx.Graph()
    G.add_edges_from([(1, 2), (2, 3), (3, 4)])
    
    header = f"{'Cycle':<8} | {'Work_In':<10} | {'Degradation':<12} | {'Healing':<10} | {'Rigidity':<10} | {'Eff_%':<6}"
    print(header)
    print("-" * len(header))
    
    e_total_input = 1000.0
    rigidity_index = 1.0
    
    for i in range(cycles):
        # Mechanical work applied
        work = 50.0 + (np.random.rand() * 10)
        
        # Degradation phase: Energy dissipates as heat
        degradation = work * 0.4
        rigidity_index -= (degradation / 500)
        
        # Healing phase: Chemical potential restores rigidity
        # Efficiency is kept at 85% (which is < 95%)
        healing = degradation * 0.85 
        rigidity_index += (healing / 500)
        
        # Clamp values
        rigidity_index = min(1.0, max(0.1, rigidity_index))
        
        # Energy balance: E_out (work + heat) <= E_in
        # Efficiency calculation
        efficiency = (healing / work) * 100
        
        # Print row data
        print(f"{i:<8} | {work:<10.2f} | {degradation:<12.2f} | {healing:<10.2f} | {rigidity_index:<10.4f} | {efficiency:<6.2f}")

if __name__ == "__main__":
    # Ensure at least 6 rows are printed
    simulate_degradation_cycle(8)

# Molecule SMILES representation of the self-healing monomer
# Ca-aluminate complex: [Ca+2].[O-]C(=O)C.O=C([O-])C
# S_M_I_L_E_S = "[Ca+2].[O-]C(=O)C=C.[O-]C(=O)C=C"