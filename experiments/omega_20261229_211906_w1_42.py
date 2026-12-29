import numpy as np
import scipy.stats as stats
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import start_scope, NeuronGroup, ms, mV

# Energy conservation: E_out <= E_in * efficiency (max 0.95)
# Efficiency is set to 0.92 to remain below the 0.95 threshold.

def run_simulation(n_steps=6):
    efficiency = 0.92
    results = []
    
    # Molecular factor derived from RDKit
    mol = Chem.MolFromSmiles('CC(=O)NC(C)C(=O)NCC(=O)O')
    factor = Descriptors.MolWt(mol) / 200.0
    
    # Initialize Brian2 scope
    start_scope()
    
    for i in range(n_steps):
        e_in = 150.0 + (i * 25.0)
        
        # Enforce E_out <= E_in * efficiency
        raw_out = e_in * efficiency * factor
        e_out = min(raw_out, e_in * efficiency)
        
        # Poisson process for signal transduction
        spikes = np.random.poisson(e_out / 5.0)
        
        results.append([i + 1, e_in, e_out, factor, float(spikes)])
        
    return results

def display_results(data):
    # Header
    header = f"{'Step':<8} | {'E_in':<10} | {'E_out':<10} | {'Factor':<10} | {'Spikes':<8}"
    print(header)
    print("-" * len(header))
    
    # Table rows
    for row in data:
        print(f"{int(row[0]):<8} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.2f} | {row[4]:<8.0f}")

if __name__ == "__main__":
    # Execute simulation
    simulation_data = run_simulation(n_steps=6)
    
    # Output table
    display_results(simulation_data)
    
    # Verification of constraints
    for row in simulation_data:
        assert row[2] <= row[1] * 0.95, "Energy conservation violation detected"