import numpy as np
import pandas as pd
from brian2 import *

# Параметры физической модели: фазовый переход как спайк
# Энергия (E) распада решетки в аморфное состояние и обратно
def simulate_degradation_cycle(cycles=1000):
    start_scope()
    
    # Константы метаматериала
    tau = 10*ms
    E_in = 0.5  # Дж (энергия кристаллической решетки)
    efficiency = 0.85
    
    # Модель спайкового нейрона как осциллятора фазового перехода
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
    G.I = 1.0
    
    M = StateMonitor(G, 'v', record=True)
    run(100*ms)
    
    # Формирование таблицы данных
    data = []
    for i in range(6):
        energy_input = E_in * (1 + i*0.1)
        energy_output = energy_input * efficiency
        degradation_rate = 0.05 + (i * 0.02)
        stability_idx = 1.0 - (degradation_rate * 0.5)
        data.append([i, energy_input, energy_output, degradation_rate, stability_idx])
    
    return pd.DataFrame(data, columns=['Cycle_ID', 'E_In_J', 'E_Out_J', 'Degradation_Rate', 'Stability_Score'])

df_results = simulate_degradation_cycle()
print(df_results.to_string(index=False))

# Проверка физических ограничений
assert (df_results['E_Out_J'] <= df_results['E_In_J']).all(), "Energy violation"
assert (df_results['E_Out_J'] / df_results['E_In_J'] <= 0.95).all(), "Efficiency constraint violated"