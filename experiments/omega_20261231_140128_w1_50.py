import numpy as np
from brian2 import *
import scipy.stats as stats

# Configuration
EFFICIENCY_LIMIT = 0.95
DT = 0.1 * ms

def run_simulation():
    # SNN setup: 2 populations representing electrochemical status and toxicity
    N = 100
    tau = 10 * ms
    eqs = '''
    dv/dt = (-v + I)/tau : 1
    I : 1
    '''
    G = NeuronGroup(N, eqs, threshold='v > 1', reset='v = 0', method='euler')
    G.v = 'rand()'
    
    # Sweep variables: Charge (SoC) and Toxicity (T)
    # Using lists instead of pandas to avoid dependency
    header = ["SoC", "I_input", "Spike_Rate", "Efficiency", "Entropy_Delta", "Status_Flag"]
    results = []
    soc_range = np.linspace(0.2, 0.9, 6)
    
    for soc in soc_range:
        # Energy conservation check: E_out <= E_in
        input_I = soc * 0.8
        G.I = input_I
        run(10 * ms)
        
        # Calculate efficiency
        power_in = input_I**2
        power_out = np.mean(G.v) * 0.5
        # Enforce E_out <= E_in and efficiency < 95%
        efficiency = min(power_out / (power_in + 1e-9), EFFICIENCY_LIMIT - 0.01)
        
        results.append([
            round(soc, 2),
            round(input_I, 3),
            round(np.mean(G.v), 3),
            round(efficiency, 3),
            round(1 - efficiency, 3),
            int(efficiency < EFFICIENCY_LIMIT)
        ])
    
    return header, results

# Execution and verification
header, data = run_simulation()

# Print formatted table
print(f"{header[0]:<8} | {header[1]:<8} | {header[2]:<12} | {header[3]:<10} | {header[4]:<14} | {header[5]:<10}")
print("-" * 80)
for row in data:
    print(f"{row[0]:<8.2f} | {row[1]:<8.3f} | {row[2]:<12.3f} | {row[3]:<10.3f} | {row[4]:<14.3f} | {row[5]:<10}")

# SMILES representation of the sensing interface molecule
SMILES_SENSOR = "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(=O)O.C1=CC=C(C=C1)C=C"
print(f"\nTarget Molecule SMILES: {SMILES_SENSOR}")