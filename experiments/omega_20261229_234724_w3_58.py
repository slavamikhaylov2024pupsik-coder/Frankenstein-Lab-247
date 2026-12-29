import numpy as np
import brian2 as b2
from brian2 import ms, mV, Hz, second, NeuronGroup
import pandas as pd

# Константы моделирования
np.random.seed(42)
b2.seed(42)

total_time = 1.0 * second
dt = 0.1 * ms
steps = int(total_time / dt)

# Инициализация SNN (модель Leaky Integrate-and-Fire на базе Brian2)
b2.defaultclock.dt = dt
tau_m = 10 * ms
V_rest = -70 * mV
V_thresh = -50 * mV
V_reset = -65 * mV

neuron_eqs = '''
dv/dt = (V_rest - v + R_m * I_syn) / tau_m : volt (unless refractory)
I_syn : amp
R_m : ohm
'''
group = NeuronGroup(10, neuron_eqs, threshold='v > V_thresh', reset='v = V_reset', refractory=5*ms, method='euler')
group.v = V_rest
group.R_m = 10.0 * 1e6 
group.I_syn = 0.0 * b2.amp

spikemon = b2.SpikeMonitor(group)

mass_frame = 100.0 
efficiencies = []
mass_history = []
power_consumed = []
power_generated = []

for i in range(steps):
    dm = 0.00001 * (group.num_neurons + np.sum(group.v > V_thresh))
    mass_frame -= dm
    gen_power = dm * 1500.0 
    
    active_neurons = np.sum(group.v > V_thresh)
    snn_power = active_neurons * 1.5e-6 
    
    if gen_power > 0:
        actual_power_out = min(snn_power, gen_power * 0.90)
        efficiency = actual_power_out / gen_power
    else:
        actual_power_out = 0.0
        efficiency = 0.0
        
    efficiencies.append(efficiency)
    mass_history.append(mass_frame)
    power_consumed.append(snn_power)
    power_generated.append(gen_power)
    
    group.I_syn = actual_power_out * 1e3 * b2.amp
    b2.run(dt, report=None)

sweep_indices = np.linspace(0, steps - 1, 8, dtype=int)
sweep_data = {
    "Step": sweep_indices,
    "Time_ms": sweep_indices * float(dt / ms),
    "Frame_Mass_g": [round(mass_history[idx], 4) for idx in sweep_indices],
    "Gen_Power_mW": [round(power_generated[idx] * 1000, 4) for idx in sweep_indices],
    "SNN_Power_mW": [round(power_consumed[idx] * 1000, 4) for idx in sweep_indices],
    "Efficiency": [round(efficiencies[idx], 4) for idx in sweep_indices],
    "Total_Spikes": [len(spikemon.t[spikemon.t <= sweep_indices[idx]*dt]) for idx in sweep_indices]
}

df_sweep = pd.DataFrame(sweep_data)
print("=== PARACONSISTENT FUSION: R&D SWEEP REPORT ==.")
print(df_sweep.to_string(index=False))

assert all(e <= 0.95 for e in efficiencies), "Violation: Efficiency exceeded 95% limit!"
assert mass_frame > 0, "Violation: Complete structural collapse before cycle completion!"

mean_eff = float(np.mean(efficiencies))
max_eff = float(np.max(efficiencies))
final_mass = float(mass_frame)
total_spikes_count = int(len(spikemon.t))

print(f"\n[METRICS COMPUTED]: Mean Eff: {mean_eff:.4f}, Max Eff: {max_eff:.4f}, Final Mass: {final_mass:.4f}g, Spikes: {total_spikes_count}")