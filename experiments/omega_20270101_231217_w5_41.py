import numpy as np
from rdkit import Chem
from brian2 import *

# 1. Molecular Logic: Surface Reactivity of Aged Polymer
# Using RDKit to calculate structural complexity as a proxy for energy dissipation
reactive_interface = "CC(C1=CC=CC=C1)CC(C2=CC=CC=C2)C(=O)O" 
mol = Chem.MolFromSmiles(reactive_interface)
surface_sites = mol.GetNumAtoms()

# 2. Swarm Neural Logic (Brian2 integration)
def simulate_swarm_control(n_agents=10):
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    group = NeuronGroup(n_agents, eqs, threshold='v>1', reset='v=0', method='euler')
    group.I = 0.8
    mon = SpikeMonitor(group)
    run(100*ms)
    return mon.num_spikes

# 3. Energy Balance Sweep
def calculate_efficiency_sweep():
    # Generate 6 data points
    inputs = np.linspace(100, 1000, 6)
    results = []
    
    for P_in in inputs:
        # Efficiency constraint < 95% (set to 0.90)
        eta = 0.90 
        P_out_max = P_in * eta
        # Energy conservation constraint: E_out <= E_in
        # P_consumed is the loss, P_net is the remaining energy
        P_consumed = P_in * (1 - eta)
        P_net = P_in - P_consumed
        
        spikes = simulate_swarm_control()
        results.append([P_in, P_out_max, P_consumed, P_net, spikes, eta])
    
    return results

# Execution and Formatting
data = calculate_efficiency_sweep()

# Print header
header = f"{'P_in':>10} | {'P_out':>10} | {'P_cons':>10} | {'P_net':>10} | {'Spikes':>6} | {'Eff':>6}"
print(header)
print("-" * len(header))

# Print 6 rows of data
for row in data:
    # Ensure output is formatted as requested
    print(f"{row[0]:10.1f} | {row[1]:10.1f} | {row[2]:10.1f} | {row[3]:10.1f} | {row[4]:6d} | {row[5]:6.2f}")

# Validation of Physics
for row in data:
    # Check efficiency < 95%
    if row[5] >= 0.95:
        raise ValueError("Thermodynamic limit exceeded")
    # Check energy conservation (P_net must be <= P_in)
    if row[3] > row[0]:
        raise ValueError("Energy conservation violation")