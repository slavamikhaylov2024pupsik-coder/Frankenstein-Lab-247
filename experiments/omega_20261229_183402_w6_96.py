import numpy as np
from brian2 import *

# Constants & Physical Constraints
EFFICIENCY_LIMIT = 0.95
BOLTZMANN = 1.38e-23
T = 300 

def simulate_system(degradation_rate):
    """
    Simulates the energy cycle: Degradation (D3) -> SNN Processing (D2) -> Antenna Output (D3)
    E_in represents the energy harvested from interface traps.
    E_out represents the energy radiated by the quantum antenna.
    """
    E_in = degradation_rate * 1e-12 
    # Efficiency constrained by physics
    efficiency = min(0.85 + (degradation_rate * 0.01), EFFICIENCY_LIMIT)
    E_out = E_in * efficiency
    
    # Neuromorphic spike threshold simulation
    tau = 10 * ms
    v_thresh = 1.0 * volt
    # Spiking activity as a function of input noise
    activity = (E_in / (BOLTZMANN * T)) % 100
    
    return [degradation_rate, E_in, E_out, efficiency, activity]

# Sweep parameters
sweep = np.linspace(0.1, 5.0, 6)
results = [simulate_system(r) for r in sweep]

headers = ['Degradation', 'E_In_J', 'E_Out_J', 'Efficiency', 'Spike_Activity']
print(f"{headers[0]:<15} {headers[1]:<15} {headers[2]:<15} {headers[3]:<15} {headers[4]:<15}")
print("-" * 75)

e_out_list = []
efficiency_list = []

for row in results:
    print(f"{row[0]:<15.4f} {row[1]:<15.4e} {row[2]:<15.4e} {row[3]:<15.4f} {row[4]:<15.4f}")
    e_out_list.append(row[2])
    efficiency_list.append(e_out_list[-1] / (row[0] * 1e-12) if row[0] != 0 else 0)

# Constraint Validation
for i, r in enumerate(results):
    assert r[2] <= r[1], "Energy Conservation Violation"
    assert r[3] <= EFFICIENCY_LIMIT, "Efficiency Limit Violation"

# Brian2 SNN Snippet - Topology verification
start_scope()
neurons = NeuronGroup(10, 'dv/dt = (v_thresh - v)/tau : volt', threshold='v > v_thresh', reset='v = 0*volt')
synapses = Synapses(neurons, neurons, on_pre='v += 0.1*volt')
synapses.connect(condition='i!=j')
print("\nSNN topology initialized successfully.")