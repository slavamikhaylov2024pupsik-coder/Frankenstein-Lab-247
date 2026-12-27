import numpy as np
import networkx as nx
from scipy.integrate import odeint

np.random.seed(42)

def simulate_bio_catalytic_system():
    # Параметры спайковой нейронной сети (LIF) и каталитического контура
    num_neurons = 6
    time_steps = 100
    dt = 0.01
    
    # Генерация синтетического EMG-подобного входного сигнала
    t = np.linspace(0, 1, time_steps)
    emg_input = np.sin(2 * np.pi * 5 * t) + 0.2 * np.random.randn(time_steps)
    emg_input = np.clip(emg_input, 0, None)
    
    # Инициализация параметров мембранного потенциала нейронов
    v_membrane = np.zeros(num_neurons)
    v_thresh = 1.0
    v_reset = 0.0
    tau = 0.05
    
    spike_matrix = np.zeros((num_neurons, time_steps))
    efficiency_log = []
    
    # Моделирование динамики LIF и термохимического отклика
    for step in range(time_steps):
        current_input = emg_input[step] * np.random.uniform(0.8, 1.2, num_neurons)
        v_membrane += (-v_membrane / tau + current_input) * dt
        
        spiked = v_membrane >= v_thresh
        spike_matrix[spiked, step] = 1.0
        v_membrane[spiked] = v_reset
        
        # Расчет эффективности каталитического контура на основе спайковой активности
        active_fraction = np.sum(spike_matrix[:, step]) / num_neurons
        # Эффективность не превышает 95% из-за омических потерь и энтропии
        base_efficiency = 70.0 + 20.0 * active_fraction - 5.0 * (1.0 - active_fraction)**2
        efficiency = np.clip(base_efficiency, 50.0, 94.5)
        efficiency_log.append(efficiency)

    # Формирование отчета в виде таблицы (>= 6 строк)
    print("Step | EMG_Input | Active_Spikes | Temp_K | Catalyst_State | Efficiency_%")
    print("-" * 65)
    
    sampled_steps = np.linspace(0, time_steps - 1, 6, dtype=int)
    for s in sampled_steps:
        step_emg = emg_input[s]
        spikes = int(np.sum(spike_matrix[:, s]))
        temp = 298.15 + step_emg * 15.4
        state = "Active" if spikes > 2 else "Damping"
        eff = efficiency_log[s]
        print(f"{s:4d} | {step_emg:9.3f} | {spikes:13d} | {temp:6.2f} | {state:14s} | {eff:12.2f}")

    return spike_matrix, efficiency_log

if __name__ == "__main__":
    simulate_bio_catalytic_system()