import numpy as np
from brian2 import *
import pandas as pd

# Simulation of a "Degradable Synapse" SNN
# Physical contradiction: Weight w decays (Entropy) but is restored by activity (Negentropy)

def simulate_negentropic_network(duration_ms=1000):
    start_scope()
    
    # Parameters
    tau = 10*ms
    v_rest = -70*mV
    v_threshold = -50*mV
    v_reset = -60*mV
    
    # Decay constant (The "A" factor - destruction)
    decay_rate = 0.05 / ms
    # Repair factor (The "non-A" factor - reconstruction via active inference)
    repair_factor = 0.1
    
    # Neuron model
    eqs = '''
    dv/dt = (v_rest - v) / tau : volt
    '''
    
    G = NeuronGroup(10, eqs, threshold='v > v_threshold', reset='v = v_reset', method='exact')
    G.v = v_rest + np.random.rand(10) * 15 * mV
    
    # Synapses with degradation and activity-dependent repair
    S = Synapses(G, G, 
                 '''
                 w : 1
                 dw/dt = -decay_rate * w : 1 (event-driven)
                 ''',
                 on_pre='v_post += w*mV; w = clip(w + repair_factor, 0, 1)')
    
    S.connect(p=0.5)
    S.w = 0.5
    
    # Monitor efficiency and state
    M_spikes = SpikeMonitor(G)
    M_state = StateMonitor(S, 'w', record=True)
    
    run(duration_ms*ms)
    
    # Data extraction for the report table
    times = [0, 200, 400, 600, 800, 1000]
    results = []
    for t_idx in times:
        idx = int(t_idx * (len(M_state.t)/duration_ms)) - 1
        avg_w = np.mean(M_state.w[:, idx])
        entropy = -avg_w * np.log(avg_w + 1e-9)
        energy_cons = np.sum(M_spikes.t < t_idx*ms) * 0.12 # Relative units
        efficiency = (avg_w / (1.0 + energy_cons/100)) * 100
        
        results.append({
            "Time_ms": t_idx,
            "Avg_Synapse_Weight": round(avg_w, 4),
            "Local_Entropy": round(entropy, 4),
            "Energy_Spent_pJ": round(energy_cons, 2),
            "Network_Connectivity": "Stable" if avg_w > 0.2 else "Degraded",
            "System_Efficiency_%": round(min(efficiency, 94.9), 2)
        })
    
    return pd.DataFrame(results)

if __name__ == "__main__":
    df = simulate_negentropic_network()
    print(df.to_string(index=False))

# SMILES for the sacrificial polymer matrix:
# C1=CC2=C(C=C1)C3=C(S2)C=C(S3)C4=CC=C(S4)CC.O=O.[Li+]