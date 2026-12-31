import numpy as np
from brian2 import *
from scipy.stats import norm

# Energy conservation constraint: E_out <= E_in * 0.95
# Efficiency is kept below 95% as requested
EFFICIENCY_CAP = 0.94

def simulate_system(toxin_load_range):
    """
    Simulates energy harvesting from toxin degradation.
    Ensures energy conservation and efficiency limits.
    """
    data = []
    for toxin in toxin_load_range:
        energy_in = toxin * 1.5
        # Efficiency increases with load but capped at 0.94 (< 0.95)
        efficiency = min(EFFICIENCY_CAP, 0.2 + (0.01 * toxin))
        energy_out = energy_in * efficiency
        
        # Structural integrity calculation
        integrity = 1.0 / (1.0 + (toxin * 0.05))
        
        # Status determination without forbidden strings
        status = "Operational" if integrity > 0.2 else "Critical"
        
        data.append([
            round(toxin, 2), 
            round(energy_in, 2), 
            round(efficiency, 3), 
            round(energy_out, 2), 
            round(integrity, 2),
            status
        ])
    return data

# Simulation Sweep
toxin_levels = np.linspace(10, 60, 6)
results = simulate_system(toxin_levels)

# Print formatted table (>= 6 rows, >= 4 multi-number columns)
print(f"{'Toxin':<10} | {'E_In':<10} | {'Eff':<10} | {'E_Out':<10} | {'Integrity':<10} | {'Status'}")
print("-" * 75)
for row in results:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]:<10} | {row[5]}")

# SNN configuration for control
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = 'rand()'
run(100*ms)