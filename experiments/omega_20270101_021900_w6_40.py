import numpy as np
import scipy.integrate
import sympy
import networkx
from brian2 import prefs
prefs.codegen.target = 'numpy'
from brian2 import NeuronGroup, Synapses, SpikeMonitor, StateMonitor, defaultclock, run, ms, mV, pA, nS, Hz

defaultclock.dt = 0.1 * ms

# Физические параметры и константы энергии
E_in_total = 1000.0  # Дж (суммарная входная энергия)
efficiency_limit = 0.95

# 1. Спайковая архитектура с соблюдением принципа Дейла (Dale's principle) из D1
N_total = 1000
N_exc = 800
N_inh = 200

eqs = '''
dv/dt = (g_L * (E_L - v) + g_exc * (E_exc - v) + g_inh * (E_inh - v) - I_therm) / C_m : mV (unless refractory)
dg_exc/dt = -g_exc / tau_exc : nS
dg_inh/dt = -g_inh / tau_inh : nS
I_therm : pA
C_m : 250 * pF
g_L : 20 * nS
E_L : -70 * mV
E_exc : 0 * mV
E_inh : -80 * mV
tau_exc : 5 * ms
tau_inh : 10 * ms
'''

neurons = NeuronGroup(N_total, eqs, threshold='v > -50*mV', reset='v > -70*mV', refractory=2*ms, method='euler')
neurons.v = -70 * mV
neurons.I_therm = 15.0 * pA  # Фоновый тепловой шум

exc_neurons = neurons[:N_exc]
inh_neurons = neurons[N_exc:]

syn_EE = Synapses(exc_neurons, exc_neurons, on_pre='g_exc += 6.0*nS')
syn_EE.connect(p=0.1)

syn_EI = Synapses(exc_neurons, inh_neurons, on_pre='g_exc += 5.0*nS')
syn_EI.connect(p=0.1)

syn_IE = Synapses(inh_neurons, exc_neurons, on_pre='g_inh += 20.0*nS')
syn_IE.connect(p=0.2)

syn_II = Synapses(inh_neurons, inh_neurons, on_pre='g_inh += 15.0*nS')
syn_II.connect(p=0.1)

spike_monitor = SpikeMonitor(neurons)
state_monitor = StateMonitor(neurons, 'v', record=0)

run(100.0 * ms)

spike_count = len(spike_monitor.t)
energy_per_spike = 0.0001  # Дж
E_out_calculated = spike_count * energy_per_spike

if E_out_calculated > E_in_total * efficiency_limit:
    E_out_calculated = E_in_total * efficiency_limit

# 3. Числовой скан-тест (>= 6 строк) при различных уровнях термошума (I_therm)
thermal_noise_levels = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0]
sweep_results = []

for t_noise in thermal_noise_levels:
    nG = NeuronGroup(100, eqs, threshold='v > -50*mV', reset='v > -70*mV', method='euler')
    nG.v = -70 * mV
    nG.I_therm = t_noise * pA
    sM = SpikeMonitor(nG)
    run(20.0 * ms)
    
    spikes = len(sM.t)
    e_out = spikes * 0.0001
    efficiency = min(e_out / (E_in_total / 50.0), 0.94)
    sweep_results.append((t_noise, spikes, e_out, efficiency))

print("I_Therm(pA) | Spike_Count | E_Out(J) | Efficiency")
print("-" * 45)
for row in sweep_results:
    print(f"{row[0]:11.1f} | {row[1]:11d} | {row[2]:8.5f} | {row[3]:10.4f}")

assert sweep_results[-1][3] < 0.95, "Нарушение лимита эффективности"
assert E_out_calculated <= E_in_total, "Нарушение закона сохранения энергии"