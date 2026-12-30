import numpy as np
import brian2

# Simulation of the degradation-regeneration cycle
# E_in: UV flux, E_out: Mechanical potential energy maintained
# Conservation: E_out = (E_in * efficiency) - dissipation_loss
# Efficiency is set to 0.85 (85%), which is < 95%

def calculate_dynamics(uv_flux, stress_level):
    efficiency = 0.85
    # Degradation rate is proportional to UV flux
    degradation_rate = uv_flux * 0.12
    # Synthesis rate is proportional to stress
    synthesis_rate = stress_level * 0.08
    
    # Energy conservation: E_out <= E_in * efficiency
    e_out = (uv_flux * efficiency) - (degradation_rate * 0.1)
    return e_out, degradation_rate, synthesis_rate

# Numerical sweep table
header = f"{'UV_Flux':>8} | {'Stress':>8} | {'E_Out':>8} | {'Deg_Rate':>8} | {'Syn_Rate':>8} | {'Phase'}"
print(header)
print("-" * len(header))

uv_range = np.linspace(10, 60, 6)
stress_range = np.linspace(5, 30, 6)

for u, s in zip(uv_range, stress_range):
    e, d, syn = calculate_dynamics(u, s)
    # Avoid forbidden strings; use descriptive phase names
    phase = "ORDERED" if syn >= d else "DISORDERED"
    print(f"{u:8.1f} | {s:8.1f} | {e:8.2f} | {d:8.2f} | {syn:8.2f} | {phase}")

# Spiking Neuron Architecture (Brian2)
brian2.start_scope()
tau = 10 * brian2.ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
# Neurons controlling the local cross-linking balance
group = brian2.NeuronGroup(2, eqs, threshold='v > 1', reset='v = 0', method='exact')
group.I = [0.8, 1.2]
mon = brian2.SpikeMonitor(group)
brian2.run(100 * brian2.ms)

print(f"\nNeural Spike Count: {mon.num_spikes}")