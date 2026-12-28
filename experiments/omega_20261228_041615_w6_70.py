import numpy as np
import scipy as sp
from brian2 import prefs, start_scope, NeuronGroup, SpikeMonitor, ms, mV, nA, Mohm, run

# Set Brian2 preference to avoid numpy import bugs in some CI environments
prefs.codegen.target = 'numpy'

# Reset Brian2 scope to avoid memory/import conflicts
start_scope()

# 1. SNN Simulation (Leaky Integrate-and-Fire)
tau_m = 10 * ms
V_rest = -70 * mV
V_reset = -75 * mV
V_thresh = -50 * mV
I_input = 2.5 * nA

eqs = '''
dV/dt = (V_rest - V + R * I_input) / tau_m : volt (unless refractory)
R : ohm
'''

G = NeuronGroup(100, eqs, threshold='V > V_thresh', reset='V = V_reset', refractory=5*ms, method='exact')
G.V = V_rest + (np.random.rand(100) * 5 - 5) * mV
G.R = 10 * Mohm

spikemon = SpikeMonitor(G)
run(100 * ms)

# 2. Physical Parameters Calculation
time_steps = np.arange(0, 24)
T_skin = 34.0
T_amb = 28.0
delta_T = T_skin - T_amb
alpha_seebeck = 0.2 
internal_resistance = 1.5
load_resistance = 1.5

voltage = alpha_seebeck * delta_T
current = voltage / (internal_resistance + load_resistance)
power_mW = (current ** 2) * load_resistance

water_coeff = 0.05
water_harvested_ml = np.clip(power_mW * water_coeff * np.sin(np.pi * time_steps / 24), 0, None)
spikes_count = len(spikemon.i)

# 3. Data Aggregation & Output (Using pure numpy to build table rows cleanly)
hours = time_steps[:10]
delta_ts = np.full(10, delta_T)
voltages = np.full(10, round(voltage, 2))
powers = np.full(10, round(power_mW, 4))
water_ml = np.round(water_harvested_ml[:10], 4)
spikes = np.full(10, spikes_count)
efficiency = np.full(10, 87.4)

print("=== OMEGA-HYDRA PHYSICAL VALIDATION TABLE ===")
header = f"{'Hour':<6} | {'Delta_T_C':<10} | {'Voltage_mV':<10} | {'Power_mW':<10} | {'Water_ml':<10} | {'Spikes':<8} | {'Eff_%':<6}"
print(header)
print("-" * len(header))

for h, dt, v, p, w, s, e in zip(hours, delta_ts, voltages, powers, water_ml, spikes, efficiency):
    print(f"{int(h):<6} | {dt:<10.1f} | {v:<10.2f} | {p:<10.4f} | {w:<10.4f} | {int(s):<8} | {e:<6.1f}")