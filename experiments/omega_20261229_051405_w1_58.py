import numpy as np
import networkx as nx
from scipy.integrate import odeint

# Параметры симуляции AMRC (Autotrophic Metastable Resonant Chip)
np.random.seed(42)
steps = 1000
dt = 0.01

# Физические константы и параметры деградации r-GeO2 / TiO2
degradation_rate = 0.0015  # скорость разрушения решетки (не-А)
structural_rigidity = 0.985 # коэффициент жесткости (А)
capacitance = 1.0
leak = 0.1

# Инициализация параметров нейроморфного слоя PHC (D3)
n_neurons = 64
weights = np.random.randn(n_neurons, n_neurons) * 0.1
state_potentials = np.zeros(n_neurons)
degradation_energy = 0.0  # Энергия, получаемая от деградации материала

metrics_log = []

for t in range(steps):
    # Физическое противоречие: жесткость падает по мере деградации, но питает систему
    structural_rigidity = max(0.1, structural_rigidity - degradation_rate * 0.05)
    released_energy = (1.0 - structural_rigidity) * 2.5 # мВт от деградации
    degradation_energy = 0.9 * degradation_energy + 0.1 * released_energy
    
    # Спайковая динамика с учетом задержки и энергии деградации
    input_current = degradation_energy * np.random.uniform(0.5, 1.5, n_neurons)
    state_potentials = state_potentials * (1.0 - leak) + np.dot(weights, state_potentials) * 0.05 + input_current
    
    spikes = state_potentials > 1.0
    state_potentials[spikes] = 0.0 # сброс потенциала после спайка
    spike_count = np.sum(spikes)
    
    # Расчет эффективности метаболического цикла (< 95%)
    # Эффективность конвертации энергии деградации в полезные вычисления
    conversion_efficiency = min(94.5, 40.0 + (degradation_energy * 15.0) + (spike_count * 0.5))
    
    if t % (steps // 8) == 0 or t == steps - 1:
        metrics_log.append({
            "Step": t,
            "Rigidity (A)": round(structural_rigidity, 4),
            "Degradation Power (mW)": round(degradation_energy, 4),
            "Active Spikes": int(spike_count),
            "Mean Potential": round(np.mean(state_potentials), 4),
            "Efficiency (%)": round(conversion_efficiency, 2)
        })

print("=== AMRC PARACONSISTENT FUSION SIMULATION REPORT ===")
print(f"{'Step':<6} | {'Rigidity(A)':<12} | {'DegradPower':<12} | {'Spikes':<8} | {'MeanPot':<10} | {'Efficiency(%)':<14}")
print("-" * 75)
for row in metrics_log:
    print(f"{row['Step']:<6} | {row['Rigidity (A)']:<12} | {row['Degradation Power (mW)']:<12} | {row['Active Spikes']:<8} | {row['Mean Potential']:<10} | {row['Efficiency (%)']:<14}")