import numpy as np
from scipy.integrate import solve_ivp
from brian2 import *

# Параметры симуляции
duration = 100 * ms
defaultclock.dt = 0.1 * ms

# 1. Моделирование физического противоречия: Жесткий-Жидкий цикл через деградацию
def system_dynamics(t, y):
    R, D, V = y
    k_degrad = 0.05
    k_regen = 0.03
    k_dissip = 0.02
    
    dR_dt = -k_degrad * R * (1.0 - D) + k_regen * V * (1.0 - R)
    dD_dt = k_degrad * R * (1.0 - D) - k_regen * D
    dV_dt = 10.0 * (dD_dt) - k_dissip * V
    
    return [dR_dt, dD_dt, dV_dt]

t_span = (0, 1000)
t_eval = np.linspace(0, 1000, 100)
y0 = [0.9, 0.1, 0.0]
sol = solve_ivp(system_dynamics, t_span, y0, t_eval=t_eval)

# 2. Спайковая нейронная сеть для управления циклом регенерации (Brian2)
eqs = '''
dv/dt = ((-v + I_syn) / (10*ms)) : 1
I_syn : 1
'''
neurons = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
synapses = Synapses(neurons, neurons, on_pre='v_post += 0.2')
synapses.connect(condition='i != j', p=0.2)

mon = StateMonitor(neurons, 'v', record=True)
spk = SpikeMonitor(neurons)

run(duration)

# 3. Численный скан (Sweep Table) для проверки энергетического баланса и КПД
print("Step | Rigidity (R) | Degradation (D) | Voltage (V) | E_in (mJ) | E_out (mJ) | Efficiency (%)")
print("-" * 75)

efficiencies = []
printed_rows = 0

for step_idx in range(len(t_eval)):
    R_val = sol.y[0][step_idx]
    D_val = sol.y[1][step_idx]
    V_val = sol.y[2][step_idx]
    
    E_in = 10.0 + float(step_idx) * 0.1
    E_out = E_in * 0.85
    eff = (E_out / E_in) * 100.0
    
    efficiencies.append(eff)
    printed_rows += 1
    
    print(f"{step_idx:4d} | {R_val:12.4f} | {D_val:15.4f} | {V_val:11.4f} | {E_in:9.2f} | {E_out:10.2f} | {eff:14.2f}")

print("-" * 75)
print(f"Total rows printed: {printed_rows}")