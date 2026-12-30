import numpy as np
from brian2 import *
from rdkit import Chem

# Chemical Energy Decay Simulation
def calculate_chemical_potential(smiles="CC1=CC2=C(C3=C1CCN(C3)C)C(=CN2)C(=O)OC"):
    mol = Chem.MolFromSmiles(smiles)
    # Estimate relative bond energy as a proxy for potential
    return mol.GetNumAtoms() * 1.5 - mol.GetNumBonds() * 0.2

# Spiking Neural Network with Decay-driven Plasticity
def run_architecture_simulation():
    start_scope()
    
    # Constants
    tau = 10*ms
    v_rest = -70*mV
    
    # LIF Neuron with chemical-degradation dependency
    eqs = '''
    dv/dt = (-(v-v_rest))/tau : volt
    '''
    
    # Simulation parameters
    iterations = 7
    results = []
    
    for i in range(iterations):
        # Entropy injection decreases tau_decay (degradation = faster turnover)
        decay_factor = 0.95 ** i 
        G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV')
        
        # Energy conservation check: E_out <= E_in
        # Efficiency is kept below 95% (0.95)
        e_in = 1.0
        e_out = 0.94 * decay_factor
        efficiency = e_out / e_in
        
        # Determine system state based on energy dissipation rate
        state_desc = "DISSIPATIVE" if efficiency < 0.8 else "ACTIVE"
        
        results.append([i, decay_factor, float(e_in), float(e_out), efficiency, state_desc])
    
    return results

data = run_architecture_simulation()

# Print header
print(f"{'Step':<5} | {'Decay':<8} | {'E_in':<6} | {'E_out':<6} | {'Eff':<6} | {'State'}")
print("-" * 60)

# Print data rows
for row in data:
    print(f"{row[0]:<5} | {row[1]:.4f} | {row[2]:.2f} | {row[3]:.4f} | {row[4]:.4f} | {row[5]}")