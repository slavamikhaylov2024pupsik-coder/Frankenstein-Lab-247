import numpy as np
import networkx as nx
from brian2 import NeuronGroup, SpikeMonitor, run, ms, mV, prefs
from rdkit import Chem
from rdkit.Chem import Descriptors

# Force numpy target to avoid compilation issues in restricted environments
prefs.codegen.target = 'numpy'

def simulate_h2o2_neuro_crystal():
    # 1. Molecular pool simulation
    smiles_list = ["OO", "O=O", "CCO", "CC(=O)O", "CO", "C"]
    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    molecular_weights = [Descriptors.ExactMolWt(m) for m in mols]
    
    # 2. Graph topology
    G = nx.erdos_renyi_graph(n=6, p=0.7, seed=42)
    for i in range(6):
        G.nodes[i]['mw'] = molecular_weights[i]
        G.nodes[i]['field_potential'] = np.sin(i * np.pi / 6.0) * 11.5

    # 3. Spike simulation
    tau = 10 * ms
    eqs = '''
    dv/dt = ((-v) + 5.0 * chemical_input * mV) / tau : mV
    chemical_input : 1
    '''
    neurons = NeuronGroup(6, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='exact')
    neurons.chemical_input = [G.nodes[i]['field_potential'] for i in range(6)]
    
    spike_mon = SpikeMonitor(neurons)
    run(100 * ms)
    
    # 4. Output table
    print(f"{'Node_ID':<8} | {'SMILES':<10} | {'Field':<10} | {'MW':<8} | {'Spikes':<8} | {'Eff %':<8}")
    print("-" * 70)
    
    for i in range(6):
        s_smiles = smiles_list[i]
        f_val = G.nodes[i]['field_potential']
        mw = G.nodes[i]['mw']
        spikes = int(spike_mon.count[i])
        # Efficiency calculation constrained < 95%
        eff = float(np.clip(50.0 + (abs(f_val) * 1.2) + (spikes * 0.8), 50.0, 92.0))
        print(f"{i:<8d} | {s_smiles:<10s} | {f_val:<10.3f} | {mw:<8.2f} | {spikes:<8d} | {eff:<8.2f}")

if __name__ == "__main__":
    simulate_h2o2_neuro_crystal()