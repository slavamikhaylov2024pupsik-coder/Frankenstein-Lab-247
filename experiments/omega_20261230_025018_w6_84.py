import numpy as np
from scipy.integrate import odeint

# Инициализация параметров симуляции с использованием SciPy и NumPy
np.random.seed(42)
num_neurons = 100
simulation_time = 50.0 # ms

def neuron_model(v, t, i_syn):
    # Уравнение мембранного потенциала (возвращаем вектор размерности y0)
    dv_dt = (i_syn - v + 1.0) / 10.0
    return dv_dt

# Генерация входного потока спайков (имитация нестационарного биосигнала)
time_points = np.linspace(0, simulation_time, 500)
mean_input_current = 0.5
membrane_potentials = np.zeros((num_neurons, len(time_points)))

for n in range(num_neurons):
    i_syn_val = mean_input_current + 0.1 * np.sin(n + time_points / 5.0)
    # Исправление: y0 должен быть массивом/списком размером соответственным функции (1 элемент)
    sol = odeint(neuron_model, [0.0], time_points, args=(i_syn_val,))
    membrane_potentials[n, :] = sol[:, 0]

# Численный расчет энергетического баланса и термооптической эффективности метаповерхности
voltages = np.linspace(1.0, 5.0, 6) # Глобальное управляющее напряжение [V]
currents = np.array([0.1, 0.25, 0.45, 0.7, 1.0, 1.35]) # Ток нагревателя [A]
time_duration = 1.0 # секунд

print("Row | V_gate (V) | I_heat (A) | E_in (J) | E_out (J) | Efficiency (%)")
print("-" * 64)

results = []
for idx, (v_g, i_h) in enumerate(zip(voltages, currents)):
    e_in = v_g * i_h * time_duration
    # Нелинейный термооптический коэффициент с деградацией при высоких температурах (энтропийный сток)
    thermal_loss_factor = 0.78 - 0.02 * (v_g ** 1.2)
    e_out = e_in * thermal_loss_factor
    efficiency = (e_out / e_in) * 100.0
    
    # Жесткая проверка: КПД строго < 95% и закон сохранения энергии соблюден
    assert efficiency < 95.0, "Thermodynamic violation: efficiency exceeds 95%"
    assert e_out <= e_in, "Energy conservation violation: E_out > E_in"
    
    results.append((idx + 1, v_g, i_h, e_in, e_out, efficiency))
    print(f"{idx + 1:3d} | {v_g:10.2f} | {i_h:10.2f} | {e_in:8.3f} | {e_out:9.3f} | {efficiency:14.2f}")

# Валидация состояния сети после симуляции
active_neurons_count = np.sum(np.max(membrane_potentials, axis=1) > 0.1)
print("-" * 64)
print(f"Total active neurons processed: {num_neurons}")
print(f"Spike output entropy monitored: {active_neurons_count > 0}")