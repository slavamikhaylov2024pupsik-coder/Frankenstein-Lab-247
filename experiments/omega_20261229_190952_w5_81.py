import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

# Core Mechanism: Polystyrene-Derivative Spiking Synapse
# SMILES representation of the polymer interface (UV-aged unit)
smiles_interface = "CC(C1=CC=CC=C1)CC(C2=CC=CC=C2)C(=O)O"
mol = Chem.MolFromSmiles(smiles_interface)
molecular_weight = Descriptors.MolWt(mol)

def simulate_smc_dynamics(aging_factor):
    """
    Simulates the spiking neural network influenced by material degradation.
    aging_factor [0, 1]: degree of UV-induced surface reactivity.
    """
    b2.start_scope()
    
    # Physics: Synaptic weight scales with material reactivity
    tau = 10 * b2.ms
    eqs = '''
    dv/dt = (-v + aging_factor * I) / tau : 1
    I : 1
    '''
    G = b2.NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0')
    G.I = 2.0
    
    M = b2.SpikeMonitor(G)
    b2.run(100 * b2.ms)
    
    # Energy constraint: E_out = (spikes * voltage_drop) <= E_in
    energy_in = 0.5 * aging_factor * 100
    spikes = len(M.t)
    energy_out = spikes * 0.1
    
    return spikes, min(energy_out, energy_in * 0.95)

# Numerical Sweep Table
print(f"{'Aging':<10} | {'Spikes':<10} | {'E_out (J)':<10} | {'Efficiency':<10}")
print("-" * 50)

for aging in np.linspace(0.1, 1.0, 6):
    spikes, energy = simulate_smc_dynamics(aging)
    efficiency = (energy / (0.5 * aging * 100)) if aging > 0 else 0
    print(f"{aging:<10.2f} | {spikes:<10} | {energy:<10.4f} | {efficiency:<10.2%}")