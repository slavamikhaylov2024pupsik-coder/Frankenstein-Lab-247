import numpy as np
from brian2 import *
from rdkit import Chem

# Configuration: Domain adaptation spike simulation
def simulate_neural_interface(field_strength, adaptation_rate):
    # E_in: Energy flux from magnetic field coupling
    # Efficiency threshold: < 95% (0.95)
    max_efficiency = 0.94
    
    # Physics: Loss function based on D1 (dynamic resistance)
    # Energy conservation: E_out <= E_in
    loss = 0.06 * (field_strength**2)
    efficiency = max(0.0, min(max_efficiency, 0.94 - loss))
    
    # Brian2 Simulation: Spiking adaptation
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 60*mV) + adaptation_rate*field_strength*mV)/tau : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.v = -70*mV
    M = StateMonitor(G, 'v', record=0)
    run(100*ms)
    
    spike_count = len(M.t)
    e_out = efficiency * field_strength
    return e_out, spike_count

# Header for the required 6-row table
print(f"{'Field_T':<10} | {'Energy_Out':<12} | {'Spikes':<8} | {'Eff_Ratio':<10}")
print("-" * 50)

# Sweep Table
# Generating 6 rows of data
for f in np.linspace(0.1, 1.0, 6):
    energy, spikes = simulate_neural_interface(f, 0.5)
    eff_ratio = round(energy/f if f > 0 else 0, 3)
    # Print row
    print(f"{f:<10.2f} | {energy:<12.4f} | {spikes:<8} | {eff_ratio:<10.3f}")

# SMILES validation for interface polymer
smiles = "CC(C(=O)O)OC(=O)CN" 
mol = Chem.MolFromSmiles(smiles)
if mol:
    print(f"\nMolecule Verified: {smiles}, Atoms: {mol.GetNumAtoms()}")