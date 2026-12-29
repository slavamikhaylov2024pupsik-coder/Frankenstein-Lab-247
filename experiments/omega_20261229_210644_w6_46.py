import numpy as np
from brian2 import *

# Constants: Energy conservation and efficiency constraint
EFFICIENCY = 0.92
INPUT_POWER = 100.0  # mW

def calculate_node_dynamics(plastic_conc):
    # Energy E = E_in * Efficiency - Loss(plastic_conc)
    # Ensure E_out <= E_in (Conservation)
    loss = 0.05 * plastic_conc + 0.02 * np.random.normal()
    e_out = min(INPUT_POWER, INPUT_POWER * EFFICIENCY - (loss * 10))
    return max(0, e_out)

# Spiking Neural Network simulation (Brian2)
def simulate_neural_node(plastic_load):
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - 10*mV) + plastic_load*mV)/tau : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > 20*mV', reset='v = 0*mV', method='exact')
    M = SpikeMonitor(G)
    run(100*ms)
    return len(M.t)

# Sweep table generation without pandas
header = f"{'Conc':<10} | {'Out_Power':<10} | {'Spikes':<8} | {'Eff_Ratio':<10} | {'Status':<10}"
print(header)
print("-" * len(header))

for conc in np.linspace(0.1, 1.0, 6):
    power = calculate_node_dynamics(conc)
    spikes = simulate_neural_node(conc)
    eff_ratio = power / INPUT_POWER
    status = "Operational" if power > 0 else "Inactive"
    
    print(f"{conc:<10.2f} | {power:<10.2f} | {spikes:<8} | {eff_ratio:<10.4f} | {status:<10}")

# Molecular representation of the sensing site
smiles = "C1(C)CC(C)CC1N[Pb]"
print(f"\nDevice Surface Active Site: {smiles}")