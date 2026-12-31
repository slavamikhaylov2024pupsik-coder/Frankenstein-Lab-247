import numpy as np
import pandas as pd
from brian2 import *

# Constant: Energy conservation constraints
EFFICIENCY_LIMIT = 0.95
TOTAL_INPUT_ENERGY = 100.0  # arbitrary units

def simulate_hnm_performance(defect_density):
    """
    Simulates the energy dissipation of a topological metamaterial
    subjected to electronic hydrodynamic flow.
    """
    # E_out = E_in * (1 - entropy_loss)
    # entropy_loss correlates with defect density
    dissipation = (defect_density * 0.15) + 0.02
    e_out = TOTAL_INPUT_ENERGY * (1 - dissipation)
    
    # Efficiency check
    efficiency = e_out / TOTAL_INPUT_ENERGY
    if efficiency > EFFICIENCY_LIMIT:
        e_out = TOTAL_INPUT_ENERGY * EFFICIENCY_LIMIT
        efficiency = EFFICIENCY_LIMIT
        
    return e_out, efficiency

# Sweep parameters
densities = np.linspace(0.1, 0.6, 6)
results = []

for d in densities:
    out, eff = simulate_hnm_performance(d)
    results.append({
        "Defect_Density": round(d, 2),
        "Energy_Out": round(out, 4),
        "Efficiency": round(eff, 4),
        "Status": "STABLE" if eff < EFFICIENCY_LIMIT else "CRITICAL"
    })

df = pd.DataFrame(results)
print(df.to_string(index=False))

# Brian2 Spiking Neural Network snippet representing HNM nodes
start_scope()
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
tau : second
'''
G = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
G.tau = 10*ms
G.I = 'rand()*5'
print("\n[HNM Neural Node State Vector]:")
print(G.v[:])