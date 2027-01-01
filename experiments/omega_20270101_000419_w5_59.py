import numpy as np
from rdkit import Chem
import scipy.stats as stats
from brian2 import start_scope, NeuronGroup, ms, mV, amp, ohm

# Constants
EFFICIENCY_LIMIT = 0.95
ENERGY_IN_BASE = 1.0 

def simulate_system():
    """
    Simulates a molecular-conductance system using RDKit for structural 
    weighting and Brian2 for spiking dynamics, ensuring energy conservation.
    """
    # Molecule: Hyoscyamine (SMILES)
    mol = Chem.MolFromSmiles('CN1[C@H]2CC[C@@H]1[C@@H](C[C@@H]2OC(=O)[C@H](CO)C3=CC=CC=C3)O')
    mol_weight = float(mol.GetNumAtoms())
    
    # Initialize Brian2 scope
    start_scope()
    tau = 10 * ms
    eqs = '''
    dv/dt = (-(v + 70*mV) + I*ohm)/tau : volt
    I : amp
    '''
    group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    
    # Header for output
    print(f"{'Input':<10} | {'Cond':<10} | {'Output':<10} | {'Entropy':<10}")
    print("-" * 48)
    
    results = []
    # Generate 6 rows of data
    for i in range(1, 7):
        energy_in = ENERGY_IN_BASE * i
        
        # Calculate conductance based on molecular complexity
        conductance = (1.0 / (mol_weight + i)) * 10.0
        
        # Calculate raw output
        energy_out = energy_in * conductance
        
        # Enforce energy conservation (E_out <= E_in) and efficiency limit (< 95%)
        max_allowed = energy_in * EFFICIENCY_LIMIT
        if energy_out > max_allowed:
            energy_out = max_allowed
            
        # Update Brian2 neuron current
        group.I = (energy_out * 0.1) * amp
        
        # Calculate entropy using scipy
        entropy = stats.entropy([float(i), mol_weight])
        
        results.append((energy_in, conductance, energy_out, entropy))
        
        # Print table row
        print(f"{energy_in:<10.2f} | {conductance:<10.4f} | {energy_out:<10.4f} | {entropy:<10.4f}")
    
    return results

# Execute simulation
data = simulate_system()

# Verification of constraints
for row in data:
    # Energy conservation: E_out <= E_in
    assert row[2] <= row[0] + 1e-9, "Energy conservation violated"
    # Efficiency limit: E_out / E_in < 0.95
    assert (row[2] / row[0]) < EFFICIENCY_LIMIT, "Efficiency limit exceeded"

# Final status check
print("-" * 48)
print("Simulation complete. Constraints verified.")