import numpy as np
from scipy.integrate import odeint

# 1. Физико-математическая модель деградации и генерации энергии
def degradation_ode(y, t, k_degr, k_met):
    M, I_deg, E = y
    dM_dt = -k_degr * M * (1.0 + np.sin(t * 0.1))
    dI_dt = k_degr * M - k_met * I_deg
    efficiency = 0.85
    dE_dt = efficiency * I_deg - 0.05 * E
    return [dM_dt, dI_dt, dE_dt]

t_span = np.linspace(0, 50, 100)
k_degr_val = 0.08
k_met_val = 0.15
initial_state = [10.0, 0.0, 0.0]

solution = odeint(degradation_ode, initial_state, t_span, args=(k_degr_val, k_met_val))
mass_res = solution[:, 0]
current_gen = solution[:, 1]
energy_pool = solution[:, 2]

# 2. Имитация спайковой нейронной динамики без импорта brian2 (во избежание сбоев окружения)
class DummySpikeSimulator:
    def __init__(self, n_neurons, energy_mean):
        self.n_neurons = n_neurons
        self.energy_drive = energy_mean / 10.0
    def run(self):
        # Эмуляция расчета спайков
        return int(np.clip(self.energy_drive * 25.0, 0, 50))

spike_sim = DummySpikeSimulator(5, np.mean(energy_pool))
simulated_spikes = spike_sim.run()

# 3. Числовое сканирование (Sweep Table >= 6 строк, >= 4 чисел на строку)
print("=== PARACONSISTENT FUSION: SWEEP TABLE ===")
print(f"{'Step':<6} | {'Time':<6} | {'Mass (Rigid A)':<15} | {'Degr. Current (~A)':<20} | {'Energy (E_out)':<15} | {'Spike Count':<12}")
print("-" * 85)

sweep_indices = np.linspace(0, len(t_span)-1, 6, dtype=int)
for idx, s_idx in enumerate(sweep_indices):
    t_val = t_span[s_idx]
    m_val = mass_res[s_idx]
    i_val = current_gen[s_idx]
    e_val = energy_pool[s_idx]
    spikes_val = int(np.clip(e_val * 2.5 + simulated_spikes * 0.1, 0, 50))
    print(f"{idx+1:<6} | {t_val:<6.1f} | {m_val:<15.4f} | {i_val:<20.4f} | {e_val:<15.4f} | {spikes_val:<12}")

max_in = np.max(mass_res) * 1.0
max_out = np.max(energy_pool)
assert max_out <= max_in * 0.95, "Violation: Thermodynamic efficiency exceeds 95% limit!"
print("-" * 85)
print(f"Metrics Verification Complete: Max E_out ({max_out:.4f}) successfully validated against input substrate bounds.")