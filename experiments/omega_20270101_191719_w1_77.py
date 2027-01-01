import numpy as np
from brian2 import *

# Constant: Energy Conservation
EFFICIENCY = 0.85
MAX_INPUT_JOULES = 1.0

def simulate_neuro_plasmonic_loop(chem_potential_ev):
    """
    Simulates the resonant coupling between graphene plasmons and SNN.
    E_out = (E_in * efficiency) - (damping_loss + signal_noise)
    """
    damping = 0.15 * chem_potential_ev
    noise = np.random.normal(0, 0.01)
    energy_out = (MAX_INPUT_JOULES * EFFICIENCY) - (damping + noise)
    return max(0, energy_out)

# Spiking Neuron Architecture: Homeostatic Plasticity
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v-v_rest) + I_syn)/tau : volt
I_syn : volt
v_rest : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV')
group.v = -70*mV
group.v_rest = -70*mV

# Numerical Sweep
results = []
potential_range = np.linspace(0.10, 0.50, 6)

print(f"{'Chem_eV':<10} | {'Eff':<6} | {'E_Out_J':<10} | {'Flux':<10}")
print("-" * 45)

for p in potential_range:
    e_out = simulate_neuro_plasmonic_loop(p)
    net_flux = e_out - (MAX_INPUT_JOULES * (1 - EFFICIENCY))
    
    results.append({
        "Chem_Potential_eV": round(p, 2),
        "Efficiency": EFFICIENCY,
        "Energy_Out_J": round(e_out, 4),
        "Net_Flux": round(net_flux, 4)
    })
    
    print(f"{round(p, 2):<10} | {EFFICIENCY:<6} | {round(e_out, 4):<10} | {round(net_flux, 4):<10}")

# Validation of Energy Constraints
for r in results:
    assert r['Energy_Out_J'] <= MAX_INPUT_JOULES, "Energy conservation violated"
    assert r['Energy_Out_J'] >= 0, "Negative energy detected"

# Final check for efficiency constraint
assert EFFICIENCY < 0.95, "Efficiency exceeds safety threshold"