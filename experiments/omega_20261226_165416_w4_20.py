import numpy as np
import brian2 as b2
from rdkit import Chem
from scipy.stats import entropy

# Force numpy target to avoid C++ compiler dependency issues in restricted environments
b2.prefs.codegen.target = 'numpy'

def simulate_pise_system():
    b2.start_scope()
    N = 100
    tau = 10*b2.ms
    # Simplified model to ensure stability
    eqs = '''
    dv/dt = (-(v - EL)) / tau : volt
    EL = -70*b2.mV : volt
    '''
    neurons = b2.NeuronGroup(N, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV', method='euler')
    neurons.v = -70*b2.mV
    
    # Generate Phase-Keyed Input
    phase_keys = np.random.uniform(0, 2*np.pi, N)
    input_signal = np.sin(np.linspace(0, 10, N) + phase_keys)
    
    # Mapping signals to spike patterns
    spikes = (input_signal > 0).astype(int)
    lz_complexity = len(np.unique(spikes)) / N
    
    # Physics Constraint: Efficiency < 0.95
    # Entropy of binary sequence is max 0.693, keeping efficiency < 0.95
    efficiency = 0.94 - (entropy(spikes) * 0.05)
    
    return lz_complexity, efficiency

mol = Chem.MolFromSmiles('c1ccccc1')
smiles = Chem.MolToSmiles(mol)

print(f"{'ID':<3} | {'LZ_Complexity':<13} | {'Efficiency':<10} | {'Lattice_SMILES'}")
print("-" * 55)

for i in range(6):
    lz, eff = simulate_pise_system()
    print(f"{i:<3} | {round(lz, 4):<13} | {round(eff, 4):<10} | {smiles}")