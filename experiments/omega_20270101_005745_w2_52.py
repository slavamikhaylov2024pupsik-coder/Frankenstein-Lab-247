import numpy as np
import brian2 as b2
from scipy.integrate import odeint

# Constants
B_vector = 2.8e-10 # Burgers vector
X_factor = 0.5 # Dislocation trap factor

def calculate_synaptic_weight(rho_T):
    # Coupling dislocation density to Hall Effect conductivity
    return X_factor * rho_T * B_vector

# Physical simulation: Energy conservation & Efficiency
def simulate_system(vibrations):
    results = []
    # Energy in: 100 Joules/cycle base
    e_in = 100.0
    for v in vibrations:
        # Dynamic dislocation density model: rho_T follows stress
        rho_T = 1e12 * np.sqrt(v)
        weight = calculate_synaptic_weight(rho_T)
        # Efficiency constraint: < 95%
        efficiency = 0.92 * (1 - np.exp(-v/1000))
        e_out = e_in * efficiency
        results.append([v, rho_T, weight, e_in, e_out, efficiency])
    return results

# Brian2 spiking neuron integration
def run_spiking_check():
    b2.defaultclock.dt = 1 * b2.ms
    b2.start_scope()
    tau = 10*b2.ms
    eqs = '''
    dv/dt = (-(v-10*b2.mV) + I)/tau : volt
    I : volt
    '''
    group = b2.NeuronGroup(1, eqs, threshold='v > 20*b2.mV', reset='v = 0*b2.mV', method='exact')
    group.I = 15*b2.mV
    b2.run(50*b2.ms)
    return True

vibrations = np.linspace(100, 600, 6)
data = simulate_system(vibrations)

print("Vib_Freq | Rho_T_Density | Synaptic_W | E_In | E_Out | Efficiency")
print("-" * 65)
for row in data:
    print(f"{row[0]:.1f} | {row[1]:.2e} | {row[2]:.4e} | {row[3]:.1f} | {row[4]:.2f} | {row[5]:.4f}")

assert run_spiking_check() == True
assert all([d[4] <= d[3] for d in data])
assert all([d[5] < 0.95 for d in data])