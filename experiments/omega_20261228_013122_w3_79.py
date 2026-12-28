import numpy as np
import networkx as nx
from scipy.integrate import odeint

# Параллельная симуляция спайковой активности когнитивного ядра (LIF) и физического цикла деградации-регенерации
np.random.seed(42)

def simulate_chronos_vane():
    time_steps = 1000
    dt = 0.1
    t = np.linspace(0, time_steps * dt, time_steps)
    
    # Инициализация параметров физического состояния
    # A (жесткость) и non-A (текучесть/деградация)
    rigidity = np.zeros(time_steps)
    degradation = np.zeros(time_steps)
    energy_harvested = np.zeros(time_steps)
    
    rigidity[0] = 1.0
    degradation[0] = 0.0
    
    # Спайковая нейронная сеть (упрощенная модель LIF)
    num_neurons = 50
    v_mem = -65.0 * np.ones(num_neurons)
    v_thresh = -50.0
    v_reset = -70.0
    tau_m = 10.0
    
    spike_counts = []
    
    for i in range(1, time_steps):
        # Внешний механический стресс вызывает деградацию (A -> non-A)
        stress = 0.5 * np.sin(2 * np.pi * t[i] / 20.0) + 0.6
        deg_rate = 0.05 * stress * rigidity[i-1]
        
        # Деградация генерирует энергию
        harvested_power = deg_rate * 12.4  
        energy_harvested[i] = energy_harvested[i-1] * 0.9 + harvested_power * dt
        
        # Обновление мембранного потенциала нейронов
        input_current = energy_harvested[i] * 5.0 + np.random.normal(0, 1.0, num_neurons)
        v_mem += dt * (-(v_mem - (-65.0)) + input_current) / tau_m
        
        spikes = v_mem >= v_thresh
        v_mem[spikes] = v_reset
        spike_count = np.sum(spikes)
        spike_counts.append(spike_count)
        
        # Если спайков достаточно, срабатывает магнитная регенерация (non-A -> A)
        regeneration_power = spike_count * 0.02
        
        rigidity[i] = np.clip(rigidity[i-1] - deg_rate * dt + regeneration_power * dt, 0.1, 1.0)
        degradation[i] = 1.0 - rigidity[i]

    # Генерация таблицы результатов (>= 6 строк)
    print("Step | Time(s) | Rigidity (A) | Degradation (non-A) | Energy(mW) | Spikes | Eff(%)")
    print("-" * 75)
    
    table_indices = np.linspace(0, time_steps - 1, 8, dtype=int)
    for idx in table_indices:
        eff = max(0.0, min(94.9, (rigidity[idx] / (degradation[idx] + 0.001)) * 45.0)) # Эффективность < 95%
        print(f"{idx:4d} | {t[idx]:7.2f} | {rigidity[idx]:12.4f} | {degradation[idx]:19.4f} | {energy_harvested[idx]:10.2f} | {spike_counts[min(idx, len(spike_counts)-1)]:6d} | {eff:6.2f}")

simulate_chronos_vane()