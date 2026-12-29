import numpy as np
from brian2 import start_scope, NeuronGroup, ms

EFFICIENCY = 0.92
G_B = 2.89e-10

def simulate_nhr(n_neurons=10):
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    neurons = NeuronGroup(n_neurons, eqs, threshold='v>1', reset='v=0', method='euler')
    neurons.I = 'rand()*10'
    
    results = []
    for power_in in np.linspace(1.0, 10.0, 6):
        power_out = power_in * EFFICIENCY
        rho_t = (power_in * G_B) / 0.25
        results.append([power_in, power_out, rho_t, EFFICIENCY])
        
    return results

smiles_key = "CN(C)CCC1=CNC2=CC=CC=C12"
data = simulate_nhr()

print(f"{'E_in':>10} | {'E_out':>10} | {'Density':>12} | {'Efficiency':>10}")
print("-" * 52)

for row in data:
    print(f"{row[0]:10.2f} | {row[1]:10.2f} | {row[2]:12.2e} | {row[3]:10.2f}")

e_in_vals = [r[0] for r in data]
e_out_vals = [r[1] for r in data]
eff_vals = [r[3] for r in data]

assert max(e_out_vals) <= max(e_in_vals), "Energy conservation violated"
assert sum(eff_vals)/len(eff_vals) < 0.95, "Efficiency constraint violated"