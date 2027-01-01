import numpy as np
import pandas as pd
from brian2 import *

# Параметры параконсистентного цикла: Энергия распада = Энергия синтеза
# E_sys(t) = E_in - (Entropy_loss + Work_done)
def simulate_stability(n_iterations=6):
    data = []
    # Константы физической системы
    decay_rate = 0.05
    synthesis_efficiency = 0.85
    
    for i in range(n_iterations):
        E_in = 100.0 * (1.0 + i * 0.1)
        # Парадокс: деградация дает импульс для синтеза
        entropy_loss = E_in * decay_rate
        potential_energy = E_in - entropy_loss
        work_done = potential_energy * synthesis_efficiency
        
        # Проверка 2-го закона термодинамики
        efficiency = work_done / E_in
        stability = (potential_energy - work_done) / E_in
        
        data.append({
            "Cycle": i + 1,
            "E_in": round(E_in, 2),
            "E_loss": round(entropy_loss, 2),
            "E_work": round(work_done, 2),
            "Efficiency": round(efficiency, 3),
            "Stability_Index": round(stability, 4)
        })
    return pd.DataFrame(data)

# Генерация отчета о стабильности
df_results = simulate_stability(6)
print(df_results.to_string(index=False))

# SNN архитектура для контроля гомеостаза (minimal world model)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.v = 'rand()'
group.I = '0.5'
run(50*ms)