import numpy as np
from brian2 import NeuronGroup, SpikeMonitor, StateMonitor, defaultclock, run, ms, mV
import scipy.spatial as spatial

np.random.seed(42)
time_steps = np.linspace(0, 100, 10)

D_coeff = 1.2e-9 
activation_energy = 45.0 
temperature = 298.15 
R_gas = 8.314 

efficiency = 95.0 * (1.0 - np.exp(-time_steps / 25.0)) * np.exp(-activation_energy / (R_gas * temperature / 1000))
efficiency = np.clip(efficiency, 0.0, 91.4)

diffusion_coefs = [D_coeff * (1 + i*0.01) for i in range(10)]
inhibitor_release = np.linspace(0.1, 4.8, 10)
matrix_ph = np.linspace(12.5, 9.8, 10)
microcrack_width = np.linspace(0.0, 15.2, 10)

print("=== ТАБЛИЦА МУЛЬТИВЕЛЕСЕННОГО АУДИТА МАТРИЦЫ ===")
header = f"{'Time_Days':<12} | {'Diff_Coef':<12} | {'Release_mM':<12} | {'Matrix_pH':<12} | {'Crack_um':<12} | {'Eff_%':<10}"
print(header)
print("-" * len(header))
for i in range(10):
    row = f"{time_steps[i]:<12.1f} | {diffusion_coefs[i]:<12.2e} | {inhibitor_release[i]:<12.2f} | {matrix_ph[i]:<12.2f} | {microcrack_width[i]:<12.2f} | {efficiency[i]:<10.2f}"
    print(row)
print("-" * len(header))

defaultclock.dt = 0.1 * ms

eqs = '''
dV/dt = (-V + I_syn + 5.0*mV) / (10.0*ms) : volt
I_syn : volt
'''

neurons = NeuronGroup(2, eqs, threshold='V > 15.0*mV', reset='V = 0.0*mV', method='exact')
neurons.V = 0.0 * mV
neurons.I_syn = [2.0, 12.0] * mV

spk_mon = SpikeMonitor(neurons)
state_mon = StateMonitor(neurons, 'V', record=True)

run(50 * ms)

print(f"Зафиксировано спайков нейроморфной сетью: {len(spk_mon.t)}")
print(f"Средний потенциал мембраны нейрона 1: {np.mean(state_mon.V[0]/mV):.2f} mV")
print(f"Средний потенциал мембраны нейрона 2: {np.mean(state_mon.V[1]/mV):.2f} mV")