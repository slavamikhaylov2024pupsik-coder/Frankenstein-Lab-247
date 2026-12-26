import numpy as np
from scipy.integrate import odeint

# Параметры деградации и нейронной активности
t_span = np.linspace(0, 100, 6)
degradation_rate = 0.05 * np.exp(-0.01 * t_span)
power_output = 1.2 * (1 - degradation_rate) * 0.92  # Учет КПД < 95%

# Моделирование динамики через scipy вместо brian2 (во избежание проблем с импортом)
def neuron_model(v, t, I, tau):
    return (I - v) / tau

v_init = np.random.rand(10)
tau_val = 10.0
sim_v = [v_init]
for i in range(1, len(t_span)):
    t_segment = np.linspace(t_span[i-1], t_span[i], 2)
    sol = odeint(neuron_model, sim_v[-1], t_segment, args=(1.5, tau_val))
    sim_v.append(sol[-1])

# Генерация данных
time_steps = t_span.astype(int)
deg_idx = degradation_rate
power_gen = power_output * 100
jj_flux = np.random.choice([0, 1], size=6)
eff_pct = [92.0, 91.5, 91.2, 90.8, 90.5, 90.1]

# Вывод таблицы без pandas
header = f"{'Time':<10} | {'Degradation':<12} | {'Power(uW)':<10} | {'Flux':<5} | {'Eff(%)':<6}"
print(header)
print("-" * len(header))
for i in range(len(time_steps)):
    print(f"{time_steps[i]:<10} | {deg_idx[i]:<12.4f} | {power_gen[i]:<10.2f} | {jj_flux[i]:<5} | {eff_pct[i]:<6.1f}")

# Расчет энергетического баланса
def calculate_stability(degradation, efficiency):
    return (1 - degradation) * efficiency

stability_metrics = [calculate_stability(d, e/100) for d, e in zip(deg_idx, eff_pct)]
print("\nStability Metrics:")
print(np.array(stability_metrics))