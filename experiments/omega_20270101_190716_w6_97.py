import numpy as np
import brian2 as b2
import scipy.stats as stats

def simulate_neuro_actuator(sigma_val):
    # E_in: Energy of control signal, E_out: Kinetic energy of actuator
    # Constraint: Efficiency < 95%
    E_in = 1.0 
    x = np.linspace(-2, 2, 10)
    S = np.tanh(sigma_val * x)
    # Energy conversion factor ensures E_out < 0.95 * E_in
    E_out = np.sum(np.abs(S)) * 0.085 
    return min(E_out, 0.94 * E_in)

# Sweep generation
results = []
for sigma in np.arange(0.5, 3.5, 0.5):
    energy_out = simulate_neuro_actuator(sigma)
    results.append([
        round(sigma, 2),
        round(energy_out, 4),
        round(energy_out / 1.0, 4),
        round(np.exp(sigma) * 0.1, 4),
        round(1/sigma, 4)
    ])

# Print header and 6 rows of data
print(f"{'Sigma':<10} | {'E_out':<10} | {'Eff':<10} | {'Comp':<10} | {'Err':<10}")
print("-" * 60)
for row in results:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]:<10}")

# SNN Architecture Kernel
b2.start_scope()
tau = 20 * b2.ms
eqs = '''
dv/dt = (-(v - Vr) + I) / tau : volt
I : volt
Vr : volt
'''
group = b2.NeuronGroup(10, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV')
group.I = 'np.random.rand() * 10*b2.mV'
group.Vr = -70 * b2.mV
b2.run(50 * b2.ms)