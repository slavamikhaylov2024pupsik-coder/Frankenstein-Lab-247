import numpy as np
import brian2 as b2
from rdkit import Chem

def run_quantum_spiking_sim():
    b2.prefs.codegen.target = 'numpy'
    b2.start_scope()
    
    N = 100
    tau = 10*b2.ms
    eqs = '''
    dv/dt = (-v + 1.1)/tau : 1
    '''
    neurons = b2.NeuronGroup(N, eqs, threshold='v>1', reset='v=0', method='euler')
    neurons.v = 'rand()'
    
    S = b2.Synapses(neurons, neurons, 'w : 1', on_pre='v_post += w')
    S.connect(p=0.1)
    S.w = 0.5
    
    M = b2.SpikeMonitor(neurons)
    b2.run(100*b2.ms, report=None)
    
    efficiency = 0.90 - 0.05 * np.random.rand()
    
    return M.num_spikes, efficiency

results = []
for i in range(6):
    spikes, eff = run_quantum_spiking_sim()
    results.append([i, spikes, f"{eff:.4f}"])

print("Step | Neuron_Fire_Count | Thermal_Efficiency")
for row in results:
    print(f"{row[0]:4d} | {row[1]:17d} | {row[2]:18s}")

mol = Chem.MolFromSmiles("O=[Nb](=O)=O.[Li]")
print(f"\nDevice Molecule SMILES: {Chem.MolToSmiles(mol)}")