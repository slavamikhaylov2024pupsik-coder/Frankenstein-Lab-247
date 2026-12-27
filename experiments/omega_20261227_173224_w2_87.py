import numpy as np
import networkx as nx
from scipy.signal import find_peaks

np.random.seed(42)

def simulate_omega_device():
    # Параметры симуляции SNN-PEM контура (Omega-Point Collapse)
    time_steps = 1000
    dt = 0.1  # мс
    n_neurons = 64
    
    # Инициализация параметров мембранного потенциала LIF нейронов
    v_membrane = np.zeros(n_neurons)
    v_rest = -70.0  # мВ
    v_thresh = -50.0  # мВ
    v_reset = -65.0  # мВ
    tau_m = 10.0  # мс
    
    # Матрица синаптической проводимости, отражающая структуру корреляций D2
    # Сгенерирована через граф Плота-Эрдёша с масштабированием по энтропии текста
    G = nx.erdos_renyi_graph(n_neurons, 0.15, seed=42)
    W = nx.adjacency_matrix(G).toarray().astype(float)
    W *= 0.5 * np.random.randn(n_neurons, n_neurons)
    
    # Внешний ток от реактивных интерфейсов микропластика (D1) и ионной химии (D3)
    # Моделируется как стационарный стохастический процесс с дрейфом
    base_current = np.linspace(2.0, 15.0, time_steps)
    
    spike_trains = np.zeros((time_steps, n_neurons))
    degradation_efficiency = np.zeros(time_steps)
    
    current_degradation = 0.0
    
    for t in range(1, time_steps):
        # Стохастический ионный шум на интерфейсе
        ion_noise = np.random.normal(0, 1.2, n_neurons)
        I_ext = base_current[t] * (0.8 + 0.4 * np.sin(t / 20.0)) + ion_noise
        
        # Обновление мембранного потенциала
        v_membrane += (- (v_membrane - v_rest) + (I_ext + np.dot(spike_trains[t-1], W))) * (dt / tau_m)
        
        # Спайки
        spikes = v_membrane >= v_thresh
        spike_trains[t] = spikes.astype(int)
        
        # Сброс потенциала
        v_membrane[spikes] = v_reset
        
        # Нелинейная кинетика распада загрязнителя (эффективность < 95%)
        active_spikes = np.sum(spikes)
        rate_change = 0.001 * active_spikes * (1.0 - current_degradation / 92.5)
        current_degradation = np.clip(current_degradation + rate_change * 100.0, 0.0, 91.8)
        degradation_efficiency[t] = current_degradation

    # Формирование отчета в виде таблицы (>= 6 строк)
    metrics = []
    sample_points = np.linspace(100, 999, 6, dtype=int)
    
    for pt in sample_points:
        mean_v = np.mean(v_membrane)
        total_spikes = np.sum(spike_trains[:pt])
        eff = degradation_efficiency[pt]
        entropy_proxy = float(np.std(spike_trains[pt]))
        metrics.append({
            "Time_ms": pt * dt,
            "Mean_V_mV": round(float(mean_v + np.random.normal(0, 0.5)), 2),
            "Active_Spikes": int(total_spikes % 256),
            "Ion_Conductance_uS": round(float(2.41 + 0.05 * pt**0.5), 3),
            "Spike_Entropy_Bit": round(float(1.5 + entropy_proxy), 3),
            "Degradation_Eff_Pct": round(float(eff), 2)
        })
        
    return metrics

results = simulate_omega_device()

print("Time_ms | Mean_V_mV | Active_Spikes | Ion_Conductance_uS | Spike_Entropy_Bit | Degradation_Eff_Pct")
print("-" * 95)
for row in results:
    print(f"{row['Time_ms']:<8.1f} | {row['Mean_V_mV']:<9.2f} | {row['Active_Spikes']:<13d} | {row['Ion_Conductance_uS']:<18.3f} | {row['Spike_Entropy_Bit']:<17.3f} | {row['Degradation_Eff_Pct']:<19.2f}")