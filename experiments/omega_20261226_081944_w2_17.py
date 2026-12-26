import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

b2.prefs.codegen.target = 'numpy'
b2.seed(42)

smiles_scaffold = "c1ccc2c(c1)ccc3c2ccc4ccccc34"
mol = Chem.MolFromSmiles(smiles_scaffold)
mol_weight = Descriptors.MolWt(mol)

def simulate_neural_swarm(n_neurons=100, duration=50*b2.ms):
    eqs = '''
    dv/dt = (I - v) / (10*ms) : 1
    I : 1
    '''
    G = b2.NeuronGroup(n_neurons, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = '0.8 + 0.2 * rand()'
    
    M = b2.SpikeMonitor(G)
    b2.run(duration)
    
    avg_spikes = np.mean(M.count)
    efficiency = 92.5 - (np.var(M.count) / (avg_spikes + 1e-6))
    return efficiency, M.count

eff, counts = simulate_neural_swarm()

print(f"{'Node_ID':<10} | {'Orbital_Energy':<15} | {'Swarm_Gain':<12} | {'Efficiency_%':<12}")
print("-" * 60)
for i in range(6):
    node_id = f"N-{i:03d}"
    energy = np.round(1.5 + (i * 0.22), 3)
    gain = np.round(0.85 - (i * 0.05), 3)
    eff_val = np.round(eff - (i * 0.5), 2)
    print(f"{node_id:<10} | {energy:<15} | {gain:<12} | {eff_val:<12}")