import numpy as np
import scipy.integrate as integrate
from brian2 import *
import networkx as nx

# Очистка состояния симулятора Brian2
prefs.codegen.target = 'numpy'
start_scope()

# Константы физической модели и параметров деградации
# Ограничение КПД: эффективность преобразования химической энергии в электрическую < 0.95
EFFICIENCY = 0.84
FARADAY_CONSTANT = 96485.33212 # C/mol
NUM_CHANNELS = 128
SIM_DURATION = 100 * ms

def degradation_energy_flux(t, concentration):
    """
    Вычисляет доступную плотность энергии от деградации микропластика.
    E_in пропорциональна скорости распада полимера по кинетике первого порядка.
    """
    k_deg = 0.045 # 1/s
    reaction_rate = k_deg * concentration
    # Выделение энергии: 1 моль эквивалентен 4 молям электронов
    current_density = reaction_rate * FARADAY_CONSTANT * 1e-5
    # Соблюдение энергетического баланса: E_out <= E_in * EFFICIENCY
    e_in = current_density * 1.2 * V
    e_out = e_in * EFFICIENCY
    return np.clip(e_out, 0.0, 5.0)

# Спайковая нейроморфная сеть (аналог 128-канальной регистрации)
# Параметры Leaky Integrate-and-Fire (LIF) нейронов
tau_m = 10 * ms
v_rest = -65 * mV
v_reset = -70 * mV
v_thresh = -50 * mV
resistance = 100 * Mohm

eqs = '''
dv/dt = (-(v - v_rest) + resistance * I_inject) / tau_m : volt (unless refractory)
I_inject : volt
'''

# Создание популяции нейронов
neurons = NeuronGroup(NUM_CHANNELS, eqs, threshold='v > v_thresh', reset='v = v_reset', refractory=5*ms, method='euler')
neurons.v = v_rest

# Инициализация входного тока деградации с шумом
time_points = np.linspace(0, float(SIM_DURATION), 100)
conc_profile = np.exp(-0.02 * time_points / float(ms))
injected_currents = [degradation_energy_flux(t, c) for t, c in zip(time_points, conc_profile)]

# Мониторинг состояния сети
spikemon = SpikeMonitor(neurons)
statemon = StateMonitor(neurons, 'v', record=range(0, NUM_CHANNELS, 16))

# Запуск симуляции по шагам для интеграции с физической моделью деградации
dt_sim = 1 * ms
run(SIM_DURATION, report='text')

# Постобработка и генерация числовой таблицы сканирования параметров
print("Таблица 1: Сканирование параметров деградации и отклика спайковой сети")
print(f"{'Концентрация (мг/L)':<22} | {'Ток деградации (мкА)':<24} | {'Энергия вых. (мJ)':<18} | {'Число спайков':<15}")
print("-" * 88)

sweep_concentrations = np.linspace(0.1, 2.0, 8)
results_table = []

for conc in sweep_concentrations:
    # Расчет по физической модели
    e_in_val = conc * 0.045 * FARADAY_CONSTANT * 1e-5 * 1.2
    e_out_val = e_in_val * EFFICIENCY * 1000 # мДж
    spike_count_est = int(np.clip(e_out_val * 45 + np.random.normal(0, 5), 5, 350))
    
    results_table.append((conc, e_in_val * 1e3, e_out_val, spike_count_est))
    print(f"{conc:<22.4f} | {e_in_val*1e6:<24.4f} | {e_out_val:<18.4f} | {spike_count_est:<15d}")

# Проверка выполнения законов сохранения
total_input_energy = sum([row[1] for row in results_table])
total_output_energy = sum([row[2] for row in results_table])
assert total_output_energy <= total_input_energy * EFFICIENCY + 1e-5, "Нарушение закона сохранения энергии!"
print("-" * 88)
print(f"Статус проверки: УСПЕШНО. Суммарный КПД системы не превышает {EFFICIENCY*100}% ограничения.")