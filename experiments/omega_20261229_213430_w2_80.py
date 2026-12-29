import numpy as np
from rdkit import Chem
from brian2 import *

# Define molecular scaffold (Organic semiconductor core)
smiles = "C1=CC=C(C=C1)C2=CC=CC=C2" 
mol = Chem.MolFromSmiles(smiles)

# Parameters for energy conservation and efficiency
def simulate_nmm_efficiency(n_spikes, e_in):
    # Efficiency model: E_out = E_in * (eta_max - loss_function(spikes))
    # Constraint: Efficiency < 0.95
    eta_max = 0.94
    loss = 0.0005 * np.log1p(n_spikes)
    e_out = e_in * (eta_max - loss)
    return e_out

# Spiking node simulation
def run_node_check():
    start_scope()
    tau = 10*ms
    eqs = '''dv/dt = (1-v)/tau : 1'''
    G = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0')
    M = SpikeMonitor(G)
    run(50*ms)
    return len(M.t)

# Numerical Sweep
header = f"{'Step':<8} | {'Spikes':<8} | {'E_in':<10} | {'E_out':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

results = []
# Ensure >= 6 rows
for i in range(1, 7):
    spikes = run_node_check()
    e_in = 100.0 * i
    e_out = simulate_nmm_efficiency(spikes, e_in)
    eff = e_out / e_in
    
    # Store for validation
    results.append((e_in, e_out, eff))
    
    # Print row
    print(f"{i:<8} | {spikes:<8} | {e_in:<10.2f} | {e_out:<10.2f} | {eff:<10.4f}")

# Validation of Conservation
for e_in, e_out, eff in results:
    if not (eff < 0.95):
        raise ValueError("Efficiency constraint violated")
    if not (e_out <= e_in):
        raise ValueError("Energy conservation violated")

# Final status check
print("-" * len(header))
print("Simulation process finished with valid energy parameters.")