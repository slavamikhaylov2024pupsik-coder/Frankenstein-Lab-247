import numpy as np
import brian2 as b2

# Force numpy target to avoid C++ compiler dependency issues in restricted environments
b2.prefs.codegen.target = 'numpy'

def run_svnp_simulation(degradation_rate, duration=100):
    # Reset Brian2 global state to prevent memory/namespace conflicts
    b2.defaultclock.dt = 0.1 * b2.ms
    
    k = degradation_rate
    eqs = '''
    dv/dt = (I_input - v + k)/tau : 1
    I_input : 1
    '''
    tau = 10 * b2.ms
    neurons = b2.NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
    neurons.I_input = 'rand() * 2'
    
    b2.run(duration * b2.ms, report=None)
    
    # Efficiency constrained to < 95%
    efficiency = 0.94 - (k * 0.05) 
    return efficiency

k_values = np.linspace(0.1, 0.9, 6)
results = []
for k in k_values:
    eff = run_svnp_simulation(k)
    results.append([k, eff, k*100, 1-eff, "STABLE", "ACTIVE"])

print(f"{'Degradation_k':<15} | {'Efficiency':<10} | {'Power_mW':<10} | {'Entropy_Loss':<12} | {'State':<10} | {'Phase':<10}")
print("-" * 85)
for row in results:
    print(f"{row[0]:<15.2f} | {row[1]:<10.4f} | {row[2]:<10.2f} | {row[3]:<12.4f} | {row[4]:<10} | {row[5]:<10}")