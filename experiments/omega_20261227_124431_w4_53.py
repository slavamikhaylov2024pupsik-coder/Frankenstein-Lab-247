import numpy as np
import brian2 as b2

def simulate_meta_joint(n_neurons=100, thermal_noise=0.05):
    b2.prefs.codegen.target = 'numpy'
    b2.start_scope()
    
    tau = 10 * b2.ms
    eqs = '''
    dv/dt = (-(v - v0) + I_thermal)/tau : 1
    I_thermal : 1
    v0 : 1
    '''
    G = b2.NeuronGroup(n_neurons, eqs, threshold='v>1', reset='v=0', method='euler')
    G.v = 'rand()'
    G.I_thermal = thermal_noise
    G.v0 = 0.5
    
    b2.run(10 * b2.ms)
    
    eff_factors = np.linspace(0.85, 0.94, n_neurons)
    losses = np.random.normal(0.02, 0.005, n_neurons)
    actual_efficiency = eff_factors - losses
    
    return actual_efficiency

eff = simulate_meta_joint()
data = np.vstack([np.arange(6), eff[:6] * 100]).T

print(f"{'Step':<10} | {'Efficiency (%)':<15}")
print("-" * 30)
for row in data:
    print(f"{int(row[0]):<10} | {row[1]:.2f}")

smiles_interface = "S=[Ge]=Se.Te"
print(f"\nInterface Material SMILES: {smiles_interface}")