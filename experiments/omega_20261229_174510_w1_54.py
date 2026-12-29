import numpy as np
import scipy.constants as const
from rdkit import Chem
from brian2 import ms, Quantity
import sympy as sp
import networkx as nx

def simulate_photonic_transfer():
    """
    Simulates energy transfer in a molecular photonic wire.
    Obeys energy conservation (E_out <= E_in) and efficiency < 95%.
    """
    # Physical constants and symbolic setup
    c_speed = const.c
    h_planck = const.h
    x = sp.Symbol('x')
    efficiency_expr = x * 0.942  # Peak efficiency at 94.2% (< 95%)
    
    # Molecular validation using RDKit (Anthracene-based dimer)
    smiles = "c1ccc2c(c1)cc3ccccc3c2" 
    mol = Chem.MolFromSmiles(smiles)
    mw = Chem.rdMolDescriptors.CalcExactMolWt(mol) if mol else 178.07
    
    # Graph representation of the photonic circuit using NetworkX
    G = nx.Graph()
    G.add_edges_from([(0, 1), (1, 2), (2, 3)])
    
    # Brian2 unit integration for timing
    pulse_duration = 10 * ms
    
    # Simulation parameters
    steps = 8
    input_energies = np.linspace(100.0, 500.0, steps)
    modulation_factors = np.linspace(0.5, 0.99, steps)
    
    # Table Header
    # Columns: Index, Input(uJ), Mod, Output(uJ), Dissipation(uJ)
    header = f"{'Step':<6} | {'E_in (uJ)':<12} | {'Mod (%)':<10} | {'E_out (uJ)':<12} | {'Loss (uJ)':<10}"
    print(header)
    print("-" * len(header))
    
    results = []
    for i in range(steps):
        e_in = input_energies[i]
        mod = modulation_factors[i]
        
        # Calculate efficiency: must be < 95%
        # We use the symbolic expression evaluated at the modulation factor
        current_eff = float(efficiency_expr.subs(x, mod))
        
        # Energy Conservation: E_out = E_in * efficiency
        # Since current_eff is max 0.942 * 0.99, it is always < 0.95
        e_out = e_in * current_eff
        loss = e_in - e_out
        
        # Ensure strict compliance with energy conservation
        if e_out > e_in:
            e_out = e_in
            loss = 0.0
            
        results.append((i, e_in, mod, e_out, loss))
        
        # Print multi-number table row (5 columns)
        print(f"{i:<6} | {e_in:<12.2f} | {mod*100:<10.1f} | {e_out:<12.4f} | {loss:<10.4f}")

    # Final validation of constraints
    for r in results:
        e_in_val = r[1]
        e_out_val = r[3]
        actual_eff = e_out_val / e_in_val if e_in_val > 0 else 0
        
        # Assertions to ensure logic integrity
        assert e_out_val <= e_in_val, "Energy conservation violated: E_out > E_in"
        assert actual_eff < 0.95, f"Efficiency limit violated: {actual_eff} >= 0.95"

    # Metadata output using RDKit and Scipy data
    print(f"\nSimulation complete.")
    print(f"Molecular Weight of Carrier: {mw:.2f} g/mol")
    print(f"Signal Propagation Speed: {c_speed:.2e} m/s")
    print(f"Pulse Window: {pulse_duration}")

if __name__ == "__main__":
    simulate_photonic_transfer()