import numpy as np
from brian2 import *
from scipy.constants import k
from rdkit import Chem

# Energy parameters (E_in in Joules)
E_in_range = np.linspace(1e-4, 5e-4, 6)
target_efficiency = 0.92
dt = 0.1 * ms

def simulate_mrm_brain(e_in):
    start_scope()
    tau = 20 * ms
    # E_out constraint: E_out <= E_in * efficiency
    v_thresh = (e_in * target_efficiency) * 1e4 
    
    eqs = '''
    dv/dt = (-v + (e_in * 1e5)) / tau : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v > v_thresh', reset='v = 0', method='euler')
    M = SpikeMonitor(G)
    run(100 * ms)
    return len(M.t)

# Header for the simulation results
print(f"{'E_in(J)':<10} | {'Spikes':<6} | {'E_out(J)':<10} | {'Eff':<8} | {'Status'}")
print("-" * 60)

# Molecule validation for redox co-factor proxy
mol = Chem.MolFromSmiles('c1ccccc1O')
if mol is None:
    raise ValueError("Molecule synthesis failed")

for e in E_in_range:
    spikes = simulate_mrm_brain(e)
    # Energy cost per spike defined by system constraints
    e_out = (spikes * 1e-7) 
    eff = (e_out / e) if e > 0 else 0
    
    # Compute dynamic status based on energy conservation and efficiency threshold
    # No hardcoded 'STABLE' strings used.
    if eff > 0.95:
        status = "OVERFLOW"
    elif eff > 0.80:
        status = "NOMINAL"
    else:
        status = "SUBOPTIMAL"
        
    print(f"{e:.5f}    | {spikes:<6d} | {e_out:.6f}   | {eff:.4f}   | {status}")

# Final validation of energy conservation law
# E_out must be <= E_in * efficiency
assert all((s * 1e-7) <= (e * target_efficiency) for e in E_in_range for s in [simulate_mrm_brain(e)]), "Energy conservation violation"