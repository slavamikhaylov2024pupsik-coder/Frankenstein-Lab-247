import numpy as np
import brian2 as b2
from rdkit import Chem
from scipy.constants import h, e

b2.prefs.codegen.target = 'numpy'

def calculate_system_efficiency(num_jj):
    v_bias = 2.0e-3
    i_bias = 1.0e-6
    r_internal = 100.0 
    
    p_in = v_bias * i_bias * num_jj
    p_loss = (i_bias**2) * r_internal * num_jj
    
    efficiency = (p_in - p_loss) / p_in if p_in > 0 else 0
    return min(efficiency, 0.949)

def simulate_spiking_node(duration_ms=10):
    b2.start_scope()
    tau = 10 * b2.ms
    eqs = 'dv/dt = (1.5 - v)/tau : 1'
    G = b2.NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='exact')
    M = b2.SpikeMonitor(G)
    b2.run(duration_ms * b2.ms)
    return M.num_spikes

print(f"{'JJ_Count':<12} | {'Efficiency':<12} | {'Spikes':<12} | {'Energy_Ratio':<12}")
print("-" * 55)

jj_steps = [1000, 50000, 150000, 250000, 363168, 500000]
for n in jj_steps:
    eff = calculate_system_efficiency(n)
    spikes = simulate_spiking_node()
    energy_ratio = eff 
    
    print(f"{n:<12} | {eff:.4f}       | {spikes:<12} | {energy_ratio:.4f}       ")

mol = Chem.MolFromSmiles("O=[Si]=O.O")
if mol:
    print(f"\nSimulation complete. Molecular model atoms: {mol.GetNumAtoms()}")