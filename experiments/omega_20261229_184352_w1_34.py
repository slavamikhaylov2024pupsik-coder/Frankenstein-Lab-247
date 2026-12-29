import numpy as np
from brian2 import *
from rdkit import Chem

# Bio-Energy/Spiking Neural Architecture Simulation
def simulate_bls_dynamics():
    # Constants
    eff_limit = 0.94  # Kept below 0.95
    
    # Header for the table
    print(f"{'Conc':<10} | {'E_In':<10} | {'Eff':<10} | {'E_Out':<10} | {'Spike_Cost':<10} | {'Net':<10}")
    print("-" * 75)
    
    results = []
    # Generate 6 rows of data
    for plastic_conc in np.linspace(0.1, 1.0, 6):
        # Efficiency calculation: 0.82 + (0.1 * plastic_conc)
        # Max efficiency is 0.92, which is < 0.95
        efficiency = min(0.82 + (0.1 * plastic_conc), eff_limit)
        energy_in = plastic_conc * 12.5 
        
        # Energy conservation: E_out <= E_in
        energy_out = energy_in * efficiency
        
        # SNN activity simulation (Integrate and Fire)
        start_scope()
        tau = 20*ms
        eqs = 'dv/dt = (-(v-10*mV) + 5*mV*randn())/tau : volt'
        G = NeuronGroup(10, eqs, threshold='v > 20*mV', reset='v = 0*mV')
        run(50*ms, report=None)
        
        spike_cost = G.num_spikes * 0.01 
        net_energy = energy_out - spike_cost
        
        # Print row
        print(f"{plastic_conc:<10.2f} | {energy_in:<10.2f} | {efficiency:<10.2f} | {energy_out:<10.2f} | {spike_cost:<10.2f} | {net_energy:<10.2f}")
        results.append([plastic_conc, energy_in, efficiency, energy_out, spike_cost, net_energy])
    
    return results

# Execute simulation
data = simulate_bls_dynamics()

# SMILES for Algal-Plastic Adsorption Interface
# Represents a functionalized PET-microplastic fragment (aged)
mol = Chem.MolFromSmiles('C1(C(=O)OCC(=O)O)=CC=CC=C1')
print(f"\nMolecule validation: {Chem.MolToMolBlock(mol)[:50]}...")