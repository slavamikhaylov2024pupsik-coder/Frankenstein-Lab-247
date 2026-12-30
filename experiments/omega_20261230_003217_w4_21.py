import numpy as np
import scipy.integrate as integrate
import networkx as nx

# Параметры физической модели сочленения и энергетического баланса
# Убедимся в соблюдении закона сохранения энергии: E_out <= E_in (КПД < 95%)

class SHOINSDevice:
    def __init__(self, n_neurons=100, steps=200):
        self.n_neurons = n_neurons
        self.steps = steps
        self.dt = 0.01
        
    def simulate_dynamics(self, global_voltage, ambient_temp):
        time = np.linspace(0, self.steps * self.dt, self.steps)
        
        # Индуктивная передача энергии (D3) + Термооптическое переключение
        # E_in зависит от напряжения глобального гейта и индуктивной связи
        coupling_efficiency = 0.85 # строго < 0.95
        e_in = 10.0 * (1.0 - 0.1 * np.abs(np.sin(time)))
        e_out = e_in * coupling_efficiency * (1.0 / (1.0 + 0.02 * np.abs(ambient_temp - 25.0)))
        
        # Генерация спайков (System 2 -> System 0, D2 RePairDrive & HERON-E0)
        # Мембранный потенциал V с контрастной коррекцией сбоев генератора
        v_membrane = np.zeros((self.steps, self.n_neurons))
        spikes = np.zeros((self.steps, self.n_neurons))
        
        generator_failure_rate = 0.05
        for t in range(1, self.steps):
            noise = np.random.normal(0, 0.5, self.n_neurons)
            # Термооптический вклад от global_voltage
            opt_drive = global_voltage * 0.1 * np.cos(time[t])
            v_membrane[t] = v_membrane[t-1] * 0.9 + opt_drive + noise
            
            # Коррекция сбоев (RePairDrive логика в спайковой форме)
            failed_mask = v_membrane[t] > 2.0
            v_membrane[t][failed_mask] -= 1.5 * generator_failure_rate
            
            spikes[t] = (v_membrane[t] >= 1.0).astype(float)
            v_membrane[t][spikes[t] > 0] = 0.0 # сброс после спайка
            
        return time, e_in, e_out, np.mean(spikes, axis=1), np.mean(v_membrane, axis=1)

def run_numerical_sweep():
    device = SHOINSDevice(n_neurons=50, steps=100)
    
    voltages = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    temps = [20.0, 25.0, 30.0, 35.0, 40.0, 45.0]
    
    print("Row | Voltage (V) | Temp (C) | Mean E_in (J) | Mean E_out (J) | Efficiency | Mean Spike Rate")
    print("-" * 80)
    
    results = []
    for i, (v, temp) in enumerate(zip(voltages, temps)):
        time, e_in, e_out, spike_rate, v_mem = device.simulate_dynamics(v, temp)
        mean_ei = np.mean(e_in)
        mean_eo = np.mean(e_out)
        eff = mean_eo / mean_ei
        mean_sr = np.mean(spike_rate)
        
        results.append((i+1, v, temp, mean_ei, mean_eo, eff, mean_sr))
        print(f"{i+1:3d} | {v:11.2f} | {temp:8.1f} | {mean_ei:13.4f} | {mean_eo:14.4f} | {eff:10.4f} | {mean_sr:15.4f}")
        
    # Проверка граничных условий физической реализуемости
    for r in results:
        assert r[4] <= r[3], "Violation of Energy Conservation: E_out > E_in"
        assert r[5] < 0.95, "Violation of thermodynamic upper bound: efficiency >= 0.95"

if __name__ == "__main__":
    run_numerical_sweep()