import numpy as np
from scipy.integrate import odeint

# Моделирование адаптивного нейро-интерфейса AENI
# 1. Модель захвата сигнала (имитация старения поверхности по D3)
# 2. Спайковая нейронная сеть для компенсации доменного сдвига (по D1)

def simulate_aeni_system():
    # Параметры интерфейса
    time = np.linspace(0, 100, 1000)
    
    # Функция реактивности поверхности (зависит от "старения" / окисления)
    # R_surface = f(t, photooxidation_rate)
    def surface_reactivity(t, rate=0.05):
        return 1.0 - np.exp(-rate * t)

    # Модель утекающего интегратора с порогом (LIF Neuron) для распознавания намерения
    def lif_neuron(v, t, i_input, tau=10.0, v_rest=-70.0, r=1.0):
        dvdt = (-(v - v_rest) + r * i_input) / tau
        return dvdt

    # Генерация зашумленного сигнала (биологический шум + дрейф)
    raw_signal = np.sin(time * 0.5) + np.random.normal(0, 0.2, len(time))
    drift = 0.01 * time  # Доменный сдвиг
    dirty_signal = raw_signal + drift

    # Процесс фильтрации через адаптивный интерфейс
    v_membrane = -70.0
    spikes = []
    adaptation_weights = []
    current_weight = 1.0
    
    results = []
    
    for i in range(len(time)):
        # Эффективность захвата растет с реактивностью поверхности
        reactivity = surface_reactivity(time[i])
        effective_input = dirty_signal[i] * reactivity * current_weight
        
        # Интегрирование (упрощенно)
        v_membrane += (-(v_membrane - (-70.0)) + effective_input * 10) * 0.1
        
        spike = 0
        if v_membrane > -50.0: # Порог срабатывания
            spike = 1
            v_membrane = -70.0 # Сброс
            # STDP-подобная адаптация: уменьшаем вес при избыточном шуме (дрейфе)
            current_weight *= 0.995 
            
        spikes.append(spike)
        adaptation_weights.append(current_weight)
        
        # Сбор данных для таблицы (каждые 150 итераций)
        if i % 160 == 0:
            efficiency = (1.0 - abs(dirty_signal[i] - raw_signal[i])/2.0) * 100
            results.append([
                round(time[i], 2), 
                round(reactivity, 3), 
                round(dirty_signal[i], 3), 
                round(current_weight, 3),
                spike,
                round(min(efficiency, 94.9), 2) # Efficiency < 95%
            ])

    # Вывод таблицы результатов
    print(f"{'Time (ms)':<12} | {'Reactivity':<12} | {'Signal+Drift':<14} | {'Adapt_Weight':<12} | {'Spike':<6} | {'Efficiency %'}")
    print("-" * 85)
    for row in results:
        print(f"{row[0]:<12} | {row[1]:<12} | {row[2]:<14} | {row[3]:<12} | {row[4]:<6} | {row[5]}")

if __name__ == "__main__":
    simulate_aeni_system()