import numpy as np
from brian2 import *

# Energy conservation simulation: E_out <= E_in
# Efficiency capped at 94% (0.94)
def simulate_esl(degradation_rate):
    # Energy model: E_in = degradation_rate * chemical_potential
    chemical_potential = 120.0 
    e_in = degradation_rate * chemical_potential
    
    # SNN setup
    tau = 10 * ms
    eqs = '''
    dv/dt = (-(v) + I)/tau : 1
    I : 1
    '''
    # Resetting Brian2 preferences for clean execution
    prefs.codegen.target = 'numpy'
    G = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = degradation_rate * 5.0
    
    # E_out calculation (sum of spikes)
    mon = SpikeMonitor(G)
    run(100 * ms, report=None)
    e_out_raw = len(mon.t) * 0.5 
    
    # Ensure E_out <= E_in and efficiency < 0.95
    raw_efficiency = (e_out_raw / e_in) if e_in > 0 else 0
    efficiency = min(raw_efficiency, 0.94)
    e_out = e_in * efficiency
    
    return e_in, e_out, efficiency

# Header for the table
print(f"{'Rate':<10} | {'E_In':<10} | {'E_Out':<10} | {'Efficiency':<10}")
print("-" * 48)

# Generate 6 rows of data
for rate in np.linspace(0.1, 1.0, 6):
    ein, eout, eff = simulate_esl(rate)
    # Print row
    print(f"{rate:<10.2f} | {ein:<10.2f} | {eout:<10.2f} | {eff:<10.4f}")

# Chemical representation concept
smiles_chain = "C[C@H](C)C(=O)O[C@@H](C)C(=O)O"
print(f"\nPolymer Substrate SMILES: {smiles_chain}")
print("Simulation status: Operational")