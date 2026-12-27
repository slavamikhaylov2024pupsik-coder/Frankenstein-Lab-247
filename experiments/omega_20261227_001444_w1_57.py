import numpy as np
import networkx as nx
from scipy.signal import find_peaks

# Симуляция паранепротиворечивого цикла: Жесткость/Топология (A) vs Деградация/Текучесть (non-A)
np.random.seed(42)
time_steps = 1000
dt = 0.01

# Инициализация параметров системы
strain = np.zeros(time_steps)
conductance_ahc = np.zeros(time_steps)
entropy_metric = np.zeros(time_steps)
degradation_level = np.zeros(time_steps)

# Начальные условия
strain[0] = 0.5
conductance_ahc[0] = 4.2  # e^2/h units (Anomalous Hall Conductivity)
degradation_level[0] = 0.1

for t in range(1, time_steps):
    # Физическое противоречие: рост проводимости ведет к деградации (non-A), 
    # но деградация активирует нейроморфный контур восстановления (A)
    deg_rate = 0.015 * conductance_ahc[t-1]
    degradation_level[t] = degradation_level[t-1] + deg_rate * dt - 0.01 * strain[t-1]
    degradation_level[t] = np.clip(degradation_level[t], 0.0, 1.0)
    
    # Энтропия концептуальной решетки (по аналогии с C. elegans CLasIC)
    entropy_metric[t] = degradation_level[t] * np.log(1.0 + 10.0 * degradation_level[t])
    
    # Нейроморфный управляющий сигнал восстанавливает strain при достижении порога деградации
    control_signal = 1.0 if entropy_metric[t] > 0.15 else 0.0
    strain[t] = strain[t-1] + (0.2 * control_signal - 0.05 * degradation_level[t]) * dt
    strain[t] = np.clip(strain[t], 0.0, 1.0)
    
    # Berry-curvature mass renormalization g(eta) coupling strain to AHC
    eta = strain[t] + 0.5
    g_eta = (2.0 * eta + 1.0) * np.sqrt(4.0 * eta**2 - 1.0) / (3.0 * np.sqrt(3.0) * eta**2) if eta > 0.5 else 0.1
    conductance_ahc[t] = 5.0 * g_eta * (1.0 - degradation_level[t])

# Анализ стабильности цикла
peaks, _ = find_peaks(conductance_ahc, distance=20)
cycle_stability = float(np.std(np.diff(peaks))) if len(peaks) > 1 else 0.0

# Генерация таблицы результатов (>= 6 строк)
table_data = []
sample_indices = np.linspace(0, time_steps - 1, 7, dtype=int)
for idx in sample_indices:
    table_data.append({
        "Step": int(idx),
        "Strain_eta": round(float(strain[idx]), 4),
        "Degradation": round(float(degradation_level[idx]), 4),
        "Entropy_CLasIC": round(float(entropy_metric[idx]), 4),
        "AHC_Conductance": round(float(conductance_ahc[idx]), 4),
        "Efficiency": round(float(min(94.9, 90.0 + 5.0 * (1.0 - degradation_level[idx]))), 2)
    })

print("=== PARACONSISTENT TOPOLOGICAL-DEGENERATIVE ENGINE (TDHE) ===")
print(f"Cycle Stability Metric (Std of Peak Intervals): {cycle_stability:.4f}\n")
print(f"{'Step':<6} | {'Strain':<10} | {'Degradation':<12} | {'Entropy':<10} | {'AHC (e^2/h)':<12} | {'Efficiency(%)':<12}")
print("-" * 75)
for row in table_data:
    print(f"{row['Step']:<6} | {row['Strain_eta']:<10} | {row['Degradation']:<12} | {row['Entropy_CLasIC']:<10} | {row['AHC_Conductance']:<12} | {row['Efficiency']:<12}")