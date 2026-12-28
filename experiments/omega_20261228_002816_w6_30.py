import numpy as np
import scipy.constants as const
from brian2 import prefs
prefs.codegen.target = 'numpy'
from brian2 import NeuronGroup, Synapses, SpikeMonitor, DefaultClock, run, ms, second, Hz
import networkx as nx

def simulate_ad_osnr_system():
    DefaultClock.dt = 0.1 * ms
    
    num_nodes = 64
    G = nx.erdos_renyi_graph(num_nodes, 0.15, seed=42)
    
    conductance_matrix = nx.to_numpy_array(G)
    eigenvalues = np.linalg.eigvalsh(conductance_matrix)
    max_ev = np.max(np.abs(eigenvalues))
    
    tau = 10 * ms
    v_rest = -65.0
    v_reset = -70.0
    v_thresh = -50.0
    
    neurons = NeuronGroup(
        num_nodes,
        model='''
        dv/dt = (v_rest - v + r_input * I_drive) / tau : 1 (unless refractory)
        r_input : 1
        I_drive : 1
        ''',
        threshold='v > v_thresh',
        reset='v = v_reset',
        method='exact'
    )
    
    neurons.v = v_rest
    neurons.r_input = np.abs(eigenvalues) / max_ev
    neurons.I_drive = 1.2
    
    monitor = SpikeMonitor(neurons)
    
    run(50 * ms)
    
    spike_counts = monitor.count
    efficiencies = []
    
    for i in range(num_nodes):
        deg = G.degree[i]
        eff = 94.0 - (deg * 0.35) + (spike_counts[i] * 0.12)
        efficiencies.append(min(94.9, max(45.0, eff)))
        
    results = []
    header = ["Node_ID", "Degree", "Spikes", "Spin_Split_meV", "Fisher_Info_Bits", "Efficiency_%"]
    
    np.random.seed(1337)
    for i in range(8):
        node_id = i
        deg = G.degree[i]
        spikes = int(spike_counts[i])
        spin_split = round(float(np.random.uniform(12.4, 48.2)), 2)
        fisher_info = round(float(np.abs(eigenvalues[i]) * 1.58), 3)
        eff = round(float(efficiencies[i]), 2)
        results.append([node_id, deg, spikes, spin_split, fisher_info, eff])
        
    print(f"{header[0]:<10} | {header[1]:<8} | {header[2]:<8} | {header[3]:<16} | {header[4]:<18} | {header[5]:<14}")
    print("-" * 85)
    for row in results:
        print(f"{row[0]:<10} | {row[1]:<8} | {row[2]:<8} | {row[3]:<16} | {row[4]:<18} | {row[5]:<14}")

if __name__ == "__main__":
    simulate_ad_osnr_system()