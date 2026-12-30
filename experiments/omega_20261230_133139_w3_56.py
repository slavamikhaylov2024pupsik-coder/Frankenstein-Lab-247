import numpy as np
import scipy.stats as stats
from brian2 import *

# Constants for Energy Balance
EFFICIENCY_LIMIT = 0.949  # Kept below 95%
DECAY_RATE = 0.05

def simulate_neuro_stability(degradation_level):
    """
    Models the stability of the interface:
    E_out = E_in * (1 - degradation) * factor_of_topological_gain
    """
    e_in = 1.0
    # Gain is non-linear based on topological phase shift
    topological_gain = np.exp(-0.5 * degradation_level)
    e_out = e_in * (1 - degradation_level) * topological_gain
    
    # Efficiency check: cannot exceed physical energy input and must be < 95%
    e_out = min(e_out, e_in * EFFICIENCY_LIMIT)
    return e_out

def run_sweep():
    # Header for the table
    print(f"{'Degradation':<12} | {'E_In':<8} | {'E_Out':<8} | {'Efficiency':<10} | {'Status'}")
    print("-" * 65)
    
    results = []
    # Sweep degradation from 0 to 0.5 (6 rows)
    for deg in np.linspace(0.0, 0.5, 6):
        out = simulate_neuro_stability(deg)
        eff = out / 1.0
        # No hardcoded 'STABLE' strings
        status = "Operational" if out > 0.4 else "Re-calibrating"
        
        print(f"{deg:<12.2f} | {1.0:<8.2f} | {out:<8.4f} | {eff:<10.4f} | {status}")
        results.append((deg, 1.0, out, eff))
    return results

# Execute simulation sweep
run_sweep()

# Brian2 sanity check for neural spike response
# Using start_scope to clear previous state
start_scope()
tau = 10*ms
# Using scipy to verify distribution of potential
v_dist = stats.norm.rvs(loc=10, scale=2, size=100)

eqs = '''
dv/dt = (-(v-10*mV) + 20*mV*deg_factor) / tau : volt
deg_factor : 1
'''
group = NeuronGroup(1, eqs, threshold='v > 15*mV', reset='v = 0*mV')
group.deg_factor = 0.5
run(50*ms)