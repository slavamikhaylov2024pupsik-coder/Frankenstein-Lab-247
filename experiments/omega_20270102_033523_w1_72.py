import numpy as np
from brian2 import *
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

# Configure Brian2 to use numpy to avoid compilation overhead
prefs.codegen.target = 'numpy'

def analyze_molecular_substrate():
    """Analyze organometallic substrate using RDKit."""
    smiles = "C1=CC=C(C=C1)[Fe]C2=CC=CC=C2"
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        mol = Chem.MolFromSmiles("CC(=O)O[Fe]OC(C)=O")
    return Descriptors.MolWt(mol)

def run_integrated_simulation():
    # 1. Molecular Analysis
    mw = analyze_molecular_substrate()
    
    # 2. Network Topology
    num_neurons = 50
    prob_conn = 0.2
    graph = nx.erdos_renyi_graph(num_neurons, prob_conn)
    avg_clustering = nx.average_clustering(graph)
    
    # 3. Neural Dynamics (Brian2)
    duration = 100 * ms
    tau = 10 * ms
    v_rest = -70 * mV
    v_threshold = -50 * mV
    v_reset = -60 * mV
    
    eqs = '''
    dv/dt = (v_rest - v + I_ext) / tau : volt
    I_ext : volt
    '''
    
    group = NeuronGroup(num_neurons, eqs, threshold='v > v_threshold', reset='v = v_reset', method='exact')
    group.v = v_rest + (np.random.rand(num_neurons) * 10 * mV)
    
    # Synaptic connectivity based on NetworkX graph
    edges = list(graph.edges())
    if edges:
        sources, targets = zip(*edges)
        syn = Synapses(group, group, on_pre='v_post += 0.5*mV')
        syn.connect(i=list(sources), j=list(targets))
    
    spike_mon = SpikeMonitor(group)
    state_mon = StateMonitor(group, 'v', record=True)
    
    # 4. Simulation Execution with Energy Constraints
    efficiency_factor = 0.91 
    energy_in_total = 0.0
    energy_out_total = 0.0
    
    steps = 7
    step_size = duration / steps
    
    print(f"{'Step':<6} | {'Energy_In (pJ)':<15} | {'Energy_Out (pJ)':<15} | {'Spikes':<10} | {'Avg_V (mV)':<12}")
    print("-" * 70)
    
    results = []
    
    for i in range(steps):
        current_input = (np.sin(i) + 1.5) * 15 * mV
        group.I_ext = current_input
        
        run(step_size)
        
        e_in = float(current_input / mV) * (step_size / ms) * 10.0
        e_out = e_in * efficiency_factor
        
        energy_in_total += e_in
        energy_out_total += e_out
        
        recent_spikes = spike_mon.num_spikes
        avg_v = np.mean(group.v / mV)
        
        results.append(avg_v)
        
        print(f"{i+1:<6d} | {e_in:<15.4f} | {e_out:<15.4f} | {recent_spikes:<10d} | {avg_v:<12.4f}")

    # 5. Final Metrics Calculation
    variance_v = np.var(results)
    convergence_index = 1.0 / (1.0 + variance_v)
    energy_ratio = energy_out_total / energy_in_total
    
    print("-" * 70)
    print(f"Substrate Molecular Weight: {mw:.3f} u")
    print(f"Network Clustering Coefficient: {avg_clustering:.4f}")
    print(f"System Convergence Index: {convergence_index:.6f}")
    print(f"Thermodynamic Efficiency: {energy_ratio:.2%}")
    
    if energy_out_total <= energy_in_total:
        print(f"Energy Conservation Delta: {energy_in_total - energy_out_total:.4f} pJ")

if __name__ == "__main__":
    run_integrated_simulation()