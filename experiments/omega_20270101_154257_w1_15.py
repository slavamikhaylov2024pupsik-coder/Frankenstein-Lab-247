import numpy as np
from brian2 import *
from rdkit import Chem

# Simulation constants
N_FIBERS = 6
E_IN = 1.0  
EFFICIENCY = 0.85  # Must be < 0.95

def calculate_synaptic_weight(c_local, geometry_factor):
    # Energy conservation: E_out = E_in * weight. 
    # Weight must be <= 1.0 to ensure E_out <= E_in.
    raw_weight = c_local * geometry_factor * EFFICIENCY
    return min(raw_weight, 1.0)

def simulate_neuro_mesh():
    # Initialize Brian2 scope
    start_scope()
    
    # Define neuron dynamics
    tau = 10 * ms
    eqs = '''
    dv/dt = (-(v - v_rest)) / tau : volt
    v_rest : volt
    '''
    group = NeuronGroup(N_FIBERS, eqs, threshold='v > -50*mV', reset='v = -70*mV')
    group.v = -70 * mV
    group.v_rest = -70 * mV
    
    # Header for the required table
    print(f"{'Fiber_ID':<10} | {'Conc_Local':<12} | {'Weight':<10} | {'Output_E':<10}")
    print("-" * 50)
    
    # Data generation loop
    for i in range(N_FIBERS):
        c_i = 0.1 * (i + 1)
        geom = 0.5 + (0.05 * i)
        weight = calculate_synaptic_weight(c_i, geom)
        e_out = E_IN * weight
        
        # Print table rows
        print(f"{i:<10} | {c_i:<12.2f} | {weight:<10.3f} | {e_out:<10.3f}")

    # Verify molecule backbone
    mol_smiles = "C(C=C)C(=O)O"
    mol = Chem.MolFromSmiles(mol_smiles)
    if mol:
        print("-" * 50)
        print(f"System status: Operational. Backbone atoms: {mol.GetNumAtoms()}")

if __name__ == "__main__":
    # Ensure we print at least 6 rows
    simulate_neuro_mesh()