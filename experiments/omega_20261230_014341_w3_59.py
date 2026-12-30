import numpy as np
import scipy.integrate as integrate

# Параметры симуляции физического субстрата и нейронной сети
np.random.seed(42)
time_steps = 1000
dt = 0.001
time_axis = np.linspace(0, time_steps * dt, time_steps)

# Физические константы и параметры материала (сегнетоэлектрический вихрь / полоса сдвига)
yield_stress_base = 1.2e9  # Па
anisotropy_coeff = 0.75
input_energy_scale = 5.0e-3  # Дж

def ferroelectric_shear_response(stress, anisotropy):
    # Инверсное масштабирование ширины полосы сдвига от предела текучести
    effective_width = 1.0 / (stress / yield_stress_base + 1e-6)
    response = effective_width * anisotropy * np.tanh(stress / (yield_stress_base * 0.5))
    return response

# Моделирование спайковой активности с фазовым кодом и петлей задержки (PHC-like Multi-Transmission Loop)
def simulate_hsf_np(steps):
        voltages = np.zeros(steps)
        spikes = np.zeros(steps)
        synaptic_states = np.zeros(steps)
        
        v_membrane = -65.0  # мВ
        v_threshold = -50.0 # мВ
        v_reset = -70.0     # мВ
        tau_m = 20.0        # мс
        
        energy_input_track = np.zeros(steps)
        energy_output_track = np.zeros(steps)
        
        current_state = 0.1
        for i in range(1, steps):
            # Входной ток с учетом анизотропии градиента энергии
            input_current = input_energy_scale * np.sin(2 * np.pi * 50 * i * dt) * anisotropy_coeff
            energy_input_track[i] = abs(input_current) * 1.0
            
            # Динамика мембранного потенциала
            dv = (-(v_membrane - (-65.0)) + input_current * 1e3 + current_state * 10.0) / tau_m
            v_membrane += dv
            
            # Спайк генерация
            if v_membrane >= v_threshold:
                spikes[i] = 1.0
                v_membrane = v_reset
                # Обновление состояния через нелинейную функцию полосы сдвига
                stress_sim = yield_stress_base * (1.0 + 0.2 * np.random.randn())
                current_state = ferroelectric_shear_response(stress_sim, anisotropy_coeff)
            else:
                spikes[i] = 0.0
                current_state *= 0.99   # утечка состояния
                
            voltages[i] = v_membrane
            synaptic_states[i] = current_state
            
            # Ограничение КПД < 95% (реальная физика)
            raw_out = spikes[i] * 0.85 * energy_input_track[i]
            energy_output_track[i] = min(raw_out, 0.85 * energy_input_track[i])
            
        return time_axis, voltages, spikes, synaptic_states, energy_input_track, energy_output_track

t, v, s, state, e_in, e_out = simulate_hsf_np(time_steps)

# Численный сканирующий проход (sweep table) для валидации параметров
sweep_anisotropy = np.linspace(0.1, 1.0, 8)
sweep_results = []

print("Anisotropy | Mean Voltage (mV) | Total Spikes | Efficiency (%) | E_in (mJ) | E_out (mJ)")
print("-" * 75)

for aniso in sweep_anisotropy:
    # Временное изменение коэффициента анизотропии для генерации таблицы
    anisotropy_coeff = aniso
    _, v_s, s_s, _, ein_s, eout_s = simulate_hsf_np(time_steps)
    
    mean_v = np.mean(v_s)
    total_spikes = np.sum(s_s)
    total_ein = np.sum(ein_s) * 1e3
    total_eout = np.sum(eout_s) * 1e3
    efficiency = (total_eout / total_ein) * 100.0 if total_ein > 0 else 0.0
    
    sweep_results.append((aniso, mean_v, total_spikes, efficiency, total_ein, total_eout))
    print(f"{aniso:10.2f} | {mean_v:17.2f} | {int(total_spikes):12d} | {efficiency:14.2f} | {total_ein:9.4f} | {total_eout:10.4f}")

print("-" * 75)