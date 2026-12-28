import numpy as np
from scipy.integrate import odeint
import time

def simulate_bc_sfu_system():
    # Параметры симуляции
    np.random.seed(42)
    time_steps = 1000
    dt = 0.1
    t = np.linspace(0, time_steps * dt, time_steps)
    
    # 1. Химическая кинетика хемотаксономического ядра (D1/D2)
    def chemical_dynamics(y, t):
        c1, c2 = y
        k1, k2, k3 = 0.15, 0.08, 0.05
        dc1_dt = k1 - k2 * c1 * c2
        dc2_dt = k2 * c1 * c2 - k3 * c2
        return [dc1_dt, dc2_dt]
    
    y0 = [1.0, 0.5]
    chem_traj = odeint(chemical_dynamics, y0, t)
    
    # 2. Неравновесная коллективная динамика спайковой нейронной сети с матричным ядром памяти (D3)
    n_neurons = 64
    memory_kernel = np.random.randn(n_neurons, n_neurons) * 0.1
    
    # Инициализация мембранных потенциалов (исправлен отступ)
    v = -65.0 + np.random.randn(n_neurons) * 5.0
    spikes_history = np.zeros((time_steps, n_neurons))
    
    # Симуляция с учетом индуктивных биохимических смещений
    efficiency_log = []
    
    for i in range(time_steps):
        chem_modulation = chem_traj[i, 0] * 2.5
        field_input = np.dot(memory_kernel, v) * 0.01
        v += 1.0 + field_input + chem_modulation + np.random.randn(n_neurons) * 0.5
        
        spikes = v >= -50.0
        spikes_history[i, :] = spikes
        v[spikes] = -70.0
        
        if i > 0:
            active_fraction = np.sum(spikes) / n_neurons
            eff = 70.0 + 20.0 * np.exp(-abs(active_fraction - 0.15))
            efficiency_log.append(eff)

    # Генерация отчета в виде таблицы (>= 5 строк)
    print("Step\tChem_C1\tChem_C2\tMean_V (mV)\tActive_Spikes\tEfficiency (%)")
    print("-" * 70)
    
    log_indices = np.linspace(0, time_steps - 1, 8, dtype=int)
    for idx in log_indices:
        step_val = t[idx]
        c1_val = chem_traj[idx, 0]
        c2_val = chem_traj[idx, 1]
        mean_v = np.mean(v)
        spk_count = np.sum(spikes_history[idx])
        eff_val = efficiency_log[min(idx, len(efficiency_log)-1)] if idx > 0 else 75.0
        print(f"{step_val:.1f}\t{c1_val:.4f}\t{c2_val:.4f}\t{mean_v:.2f}\t\t{int(spk_count)}\t\t{eff_val:.2f}")

if __name__ == "__main__":
    simulate_bc_sfu_system()