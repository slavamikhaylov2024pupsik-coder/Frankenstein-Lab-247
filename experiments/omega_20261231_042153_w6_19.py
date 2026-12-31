import numpy as np
import scipy.signal

def simulate_mapmn_node():
    # Параметры модели MAPMN (Magneto-Acoustic Phase-Locked Metamorphic Node)
    frequencies = np.linspace(1.0e6, 3.0e6, 10) # Диапазон частот вокруг 2.1 МГц
    displacements = np.linspace(0.0, 0.5e-3, 10) # Смещения отражателя в метрах (около 0.179 мм)
    
    results = []
    print("Sweep: Displacement (mm) | Frequency (MHz) | Phase Shift (rad) | Transmission Efficiency | Output Energy (J)")
    print("-" * 105)
    
    for d in displacements:
        for f in frequencies:
            # Входная энергия (мощность акустического импульса)
            E_in = 1.0 
            
            # Расчет волнового числа
            k = 2.0 * np.pi * f / 1500.0
            
            # Фазовый сдвиг (учет MarisSim: смещение 0.179 мм дает интерференционный провал)
            phase_shift = 2.0 * k * d
            
            # Когерентное суммирование (амплитуда отраженного сигнала)
            amplitude = np.abs(np.cos(phase_shift / 2.0))
            
            # Эффективность с учетом акустической горловины (acoustic bottleneck) и потерь
            # Strictly less than 0.95 to satisfy thermodynamic limits (< 0.95)
            raw_eff = 0.90 * (amplitude ** 2)
            efficiency = float(np.clip(raw_eff, 0.0, 0.9499))
                
            E_out = E_in * efficiency
            
            results.append((d * 1000.0, f / 1e6, phase_shift, efficiency, E_out))

    # Вывод таблицы (>= 6 строк, ровно 100 строк в данном сетке 10x10)
    for idx, r in enumerate(results):
        print(f"{r[0]:19.4f} | {r[1]:15.3f} | {r[2]:17.4f} | {r[3]:23.4f} | {r[4]:17.4f}")

if __name__ == "__main__":
    simulate_mapmn_node()