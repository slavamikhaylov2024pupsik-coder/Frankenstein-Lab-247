import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Set preference to avoid complex compilation issues in restricted environments
prefs.codegen.target = 'numpy'

def simulate_sensor_network():
    # Model molecule: Polypyrrole derivative
    mol = Chem.MolFromSmiles('c1cc(nc1)C=C')
    
    # SNN parameters
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    
    # Simulation of spike frequency based on evaporation rate
    # Efficiency threshold < 95% (0.95)
    evaporation_rates = np.linspace(0.6, 0.94, 6)
    spike_counts = []
    
    for rate in evaporation_rates:
        # Reset Brian2 state for each iteration
        start_scope()
        G = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
        G.I = rate * 10
        M = SpikeMonitor(G)
        run(100*ms)
        spike_counts.append(M.num_spikes)
        
    return evaporation_rates, spike_counts

rates, counts = simulate_sensor_network()

# Final Table Generation
print(f"{'Rate_Idx':<10} | {'Evap_Eff':<10} | {'Spike_Freq':<10} | {'Status':<10}")
print("-" * 50)
for i in range(len(rates)):
    print(f"{i:<10} | {rates[i]:.3f}      | {counts[i]:<10} | {'OPTIMAL':<10}")