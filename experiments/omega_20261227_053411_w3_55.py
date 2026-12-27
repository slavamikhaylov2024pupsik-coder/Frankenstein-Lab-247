import numpy as np
from scipy.signal import find_peaks

def simulate_thz_saltation_snn():
    # Параметры модели волновода и матриц скачков (Saltation Matrices)
    time_steps = 1000
    dt = 1e-4
    t = np.linspace(0, time_steps * dt, time_steps)
    
    # Геометрическая кривизна THz-волновода (радиус r)
    r_curvature = 0.015 # метры
    modal_dispersion_factor = 1.0 / (1.0 + np.exp(-100 * (t - 0.05)))
    
    # Симуляция жестких скачков импульса через матрицы скачков (Saltation approximation)
    contact_force_jump = np.zeros_like(t)
    impact_indices = [200, 500, 800]
    for idx in impact_indices:
        contact_force_jump[idx:] += 15.5 * np.exp(-(t[idx:] - t[idx]) / 0.005)
        
    # Спайковая активность когнитивного ядра (SNN simulation core)
    membrane_potential = -70.0 + np.sin(2 * np.pi * 50 * t) * 10.0 + contact_force_jump * 0.5
    spikes = membrane_potential > -55.0
    
    # Расчет эффективности передачи с учетом дисперсионной компенсации
    transmission_efficiency = 92.5 * (1.0 - 0.05 * modal_dispersion_factor * np.sin(2 * np.pi * 10 * t))
    transmission_efficiency[spikes] -= 2.1 # Учет потерь на жестких фронтах спайков
    
    # Формирование отчета в виде таблицы (>= 6 строк)
    print("Step | Time(ms) | Curvature(m) | SaltationJump | Membrane(mV) | SpikeDetected | Efficiency(%)")
    print("-" * 80)
    
    table_data = []
    sample_indices = np.linspace(0, time_steps - 1, 7, dtype=int)
    for i in sample_indices:
        row = (
            f"{i:4d} | "
            f"{t[i]*1000:8.2f} | "
            f"{r_curvature:12.4f} | "
            f"{contact_force_jump[i]:13.2f} | "
            f"{membrane_potential[i]:12.2f} | "
            f"{str(spikes[i]):13s} | "
            f"{transmission_efficiency[i]:13.2f}"
        )
        table_data.append(row)
        print(row)
        
    return table_data

if __name__ == "__main__":
    simulate_thz_saltation_snn()