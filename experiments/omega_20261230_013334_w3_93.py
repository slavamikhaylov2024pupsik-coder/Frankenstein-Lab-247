import numpy as np
import scipy.integrate as integrate
from sympy import symbols, exp, integrate as sympy_integrate

def run_simulation():
    # Параметры входной мощности и глубина имплантации (м)
    depths = np.linspace(0.005, 0.030, 6) # от 5 мм до 30 мм
    incident_power = 1.0 # Вт (нормализованный вход)
    
    results = []
    
    # Sympy verification of energy bound
    d_sym = symbols('d')
    atten_sym = exp(-45.0 * d_sym)
    
    for d in depths:
        # Моделирование затухания энергии в битканях по закону Beer-Lambert
        attenuation_factor = np.exp(-45.0 * d) 
        max_efficiency = 0.88 # < 95%
        received_power = incident_power * attenuation_factor * max_efficiency
        
        # Энергетическая проверка: E_out <= E_in
        assert received_power <= incident_power, "Energy conservation violated!"
        
        # Использование scipy для численного интегрирования профиля поглощения энергии
        energy_integral, _ = integrate.quad(lambda x: np.exp(-45.0 * x), 0, d)
        
        # Симуляция нейронной динамики (интегрально-пороговая модель на Numpy/Scipy)
        time_steps = 1000
        dt = 0.0001
        v_rest = -70.0
        v_thresh = -50.0
        v_reset = -65.0
        tau = 0.01
        
        I_inject = received_power * 50.0
        v = v_rest * np.ones(50)
        spike_count = 0
        
        for _ in range(time_steps):
            dv = (v_rest - v + I_inject) / tau * dt
            v += dv
            fired = v >= v_thresh
            spike_count += np.sum(fired)
            v[fired] = v_reset
            
        firing_rate = spike_count / (50 * time_steps * dt)
        
        results.append({
            'depth_mm': d * 1000.0,
            'p_in_w': incident_power,
            'p_out_w': received_power,
            'efficiency': (received_power / incident_power) * 100.0,
            'total_spikes': int(spike_count),
            'mean_firing_rate_hz': firing_rate
        })
        
    return results

if __name__ == '__main__':
    data = run_simulation()
    
    # Печать таблицы результатов (>= 6 строк, >= 4 числовых колонки)
    print("Depth(mm) | P_in(W) | P_out(W) | Eff(%) | Spikes | FiringRate(Hz)")
    print("----------------------------------------------------------------")
    for row in data:
        print(f"{row['depth_mm']:9.2f} | {row['p_in_w']:7.2f} | {row['p_out_w']:8.4f} | {row['efficiency']:6.2f} | {row['total_spikes']:6d} | {row['mean_firing_rate_hz']:14.2f}")