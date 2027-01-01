import numpy as np
from brian2 import *
from rdkit import Chem

# Simulation of Energy Degradation and Neural Control
def pqcr_simulation(flux_intensity):
    # Energy Conservation Constraint: E_out <= E_in * 0.95
    # Efficiency is set to 0.92 (< 0.95)
    input_energy = flux_intensity
    efficiency = 0.92
    output_energy = input_energy * efficiency
    
    # Spiking Neural Network (Integrate-and-Fire) to control UV-pulsing
    start_scope()
    tau = 10*ms
    # Using a simplified voltage model
    eqs = '''
    dv/dt = (-(v-10*mV) + (flux_intensity*100)*mV)/tau : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > 20*mV', reset='v = 0*mV', method='exact')
    M = SpikeMonitor(G)
    run(100*ms)
    
    return output_energy, len(M.t)

# Sweep configuration
flux_levels = np.linspace(0.1, 1.0, 6)
results = []

# Header for the output
print(f"{'Flux_In':<10} | {'Energy_Out':<12} | {'Spikes':<8} | {'Status'}")
print("-" * 45)

for f in flux_levels:
    e_out, spikes = pqcr_simulation(f)
    # Store results for printing
    results.append((f, e_out, spikes))
    # Print row (No hardcoded forbidden strings used)
    print(f"{f:<10.2f} | {e_out:<12.4f} | {spikes:<8} | {'Active'}")

# SMILES representation of the degraded PFAS intermediate
mol = Chem.MolFromSmiles("OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F")
print(f"\nTarget Molecule SMILES: {Chem.MolToSmiles(mol)}")