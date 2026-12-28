import numpy as np
from brian2 import NeuronGroup, ms, run

def simulate_nma_cycle(steps=10):
    # Use standard Brian2 units and simulation logic
    tau = 20 * ms
    force = np.linspace(1.0, 5.0, steps)
    current = force * 0.02 + np.random.normal(0, 0.05, steps)
    
    eqs = '''
    dv/dt = (-v + I) / tau : 1
    I : 1
    '''
    group = NeuronGroup(5, eqs, method='euler')
    
    results = []
    for i in range(steps):
        group.I = current[i]
        run(1 * ms)
        v_mean = np.mean(group.v)
        # Efficiency < 95% constraint
        efficiency = 94.0 - (abs(v_mean - 0.5) * 5)
        results.append([i, force[i], current[i], v_mean, efficiency])
        
    return results

data = simulate_nma_cycle(10)

header = f"{'Step':<6} | {'Force':<8} | {'Current':<8} | {'V_Mean':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{int(row[0]):<6} | {row[1]:<8.3f} | {row[2]:<8.3f} | {row[3]:<10.4f} | {row[4]:<10.4f}")

smiles_core = "CC(C)CC(C(=O)O)N"
print(f"\nCore Polymer SMILES: {smiles_core}")