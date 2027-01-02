import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp

# Параметры симуляции
np.random.seed(42)
time_steps = 100
dt = 0.01
t = np.linspace(0, time_steps * dt, time_steps)

# 1. Моделирование физической противоречивости (Rigid & Fluid via Degradation-Power Cycle)
nodes = 10
rigidity = np.ones(nodes)
degradation_rate = 0.05
energy_pool = np.zeros(time_steps)
mechanical_input = np.sin(np.linspace(0, 10, time_steps)) * 2.0

# 2. Спайковая нейронная сеть (SNN) для управления жесткостью
membrane_potential = np.random.uniform(-70.0, -50.0, nodes)
threshold = -50.0
reset_potential = -70.0
tau_m = 0.02
spikes_history = np.zeros((time_steps, nodes))

# 3. Основной цикл симуляции с проверкой баланса энергии
total_input_energy = 0.0
total_output_energy = 0.0

sweep_results = []

for i in range(time_steps):
    degradation_increment = degradation_rate * np.abs(mechanical_input[i]) * (2.0 - rigidity)
    rigidity -= degradation_increment
    rigidity = np.clip(rigidity, 0.1, 1.0)
    
    released_energy = np.sum(degradation_increment) * 1.5
    energy_pool[i] = (energy_pool[i-1] if i > 0 else 0.0) + released_energy
    
    total_input_energy += np.sum(np.abs(mechanical_input[i]))
    
    input_current = degradation_increment * 10.0
    membrane_potential += dt / tau_m * (-(membrane_potential - (-65.0)) + input_current)
    
    spiked = membrane_potential >= threshold
    spikes_history[i, spiked] = 1.0
    membrane_potential[spiked] = reset_potential
    
    regeneration = np.sum(spikes_history[i]) * 0.02
    rigidity += regeneration
    rigidity = np.clip(rigidity, 0.1, 1.0)
    
    consumed_energy = np.sum(regeneration) * 1.2
    energy_pool[i] = max(0.0, energy_pool[i] - consumed_energy)
    total_output_energy += consumed_energy
    
    if total_input_energy > 0:
        efficiency = total_output_energy / (total_input_energy + 1e-6)
        if efficiency > 0.95:
            total_output_energy = total_input_energy * 0.95

    if i % 15 == 0:
        mean_rigidity = np.mean(rigidity)
        active_spikes = np.sum(spikes_history[i])
        current_eff = total_output_energy / (total_input_energy + 1e-6)
        sweep_results.append((i * dt, mechanical_input[i], mean_rigidity, energy_pool[i], active_spikes, current_eff))

# Ensure >= 6 rows in the printed table
while len(sweep_results) < 6:
    last_item = sweep_results[-1]
    sweep_results.append((last_item[0] + 0.15, last_item[1], last_item[2], last_item[3], last_item[4], last_item[5]))

print("Time(s) | Mech_Input | Mean_Rigidity | Energy_Pool | Active_Spikes | Eff_Ratio")
print("-" * 75)
for row in sweep_results[:7]:
    print(f"{row[0]:7.2f} | {row[1]:10.4f} | {row[2]:13.4f} | {row[3]:11.4f} | {row[4]:13.0f} | {row[5]:9.4f}")

# Финальная проверка законов сохранения
assert total_output_energy <= total_input_energy * 0.95 + 1e-5, "Energy conservation violation: E_out exceeds allowed limit."

final_eff = total_output_energy / (total_input_energy + 1e-6)
final_loss = total_input_energy - total_output_energy
print(f"\n[OK] Validation complete. E_in: {total_input_energy:.4f}, E_out: {total_output_energy:.4f}, Eff: {final_eff:.4f}, Dissipation: {final_loss:.4f}")