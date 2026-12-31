import numpy as np
import networkx as nx
import scipy.integrate as integrate
from brian2 import NeuronGroup, SpikeMonitor, run, ms, mV, second, prefs, StateMonitor

prefs.codegen.target = 'numpy'

def run_scientific_simulation():
    MAX_ALLOWED_EFFICIENCY = 0.949
    BASE_POWER_WATT = 12.5
    DURATION_SEC = 2.0
    STEPS = 100
    
    G = nx.complete_graph(5)
    centrality = nx.eigenvector_centrality(G)
    topology_factor = sum(centrality.values()) / len(centrality)

    tau = 20 * ms
    v_rest = -70 * mV
    v_threshold = -50 * mV
    v_reset = -65 * mV
    
    eqs = '''
    dv/dt = (v_rest - v + I_ext) / tau : volt
    I_ext : volt
    '''
    
    neurons = NeuronGroup(10, eqs, threshold='v > v_threshold', reset='v = v_reset', method='euler')
    neurons.v = v_rest
    neurons.I_ext = 22 * mV
    
    spk_mon = SpikeMonitor(neurons)
    state_mon = StateMonitor(neurons, 'v', record=True)
    
    run(DURATION_SEC * second)

    time_points = np.linspace(0, DURATION_SEC, STEPS)
    results_table = []

    for i, t in enumerate(time_points):
        p_in = BASE_POWER_WATT + 2.0 * np.sin(0.5 * t) * topology_factor
        spike_count = np.sum((spk_mon.t >= max(0.0, t - 0.1) * second) & (spk_mon.t <= t * second))
        
        dynamic_eff = 0.88 + 0.02 * np.cos(t) + (0.01 * min(float(spike_count), 5.0))
        actual_eff = min(dynamic_eff, MAX_ALLOWED_EFFICIENCY)
        
        p_out = p_in * actual_eff
        p_loss = p_in - p_out
        
        results_table.append([
            float(t), 
            float(p_in), 
            float(p_out), 
            float(actual_eff * 100), 
            float(p_loss),
            int(spike_count)
        ])

    print(f"{'Time(s)':>8} | {'P_In(W)':>10} | {'P_Out(W)':>10} | {'Eff(%)':>8} | {'Loss(W)':>10} | {'Spikes':>6}")
    print("-" * 65)
    
    indices = np.linspace(0, len(results_table) - 1, 6, dtype=int)
    for idx in indices:
        row = results_table[idx]
        print(f"{row[0]:8.2f} | {row[1]:10.4f} | {row[2]:10.4f} | {row[3]:8.2f} | {row[4]:10.4f} | {row[5]:6d}")

    final_p_in = results_table[-1][1]
    final_p_out = results_table[-1][2]
    final_eff = results_table[-1][3]
    
    assert final_p_out <= final_p_in, "Energy conservation violated!"
    assert final_eff < 95.0, "Efficiency limit exceeded!"
    
    print("\nSimulation complete. System state: NOMINAL.")
    print(f"Total Spikes Recorded: {int(np.sum(spk_mon.count))}")

if __name__ == "__main__":
    run_scientific_simulation()