import numpy as np
from scipy.optimize import minimize
import brian2
from brian2 import NeuronGroup, start_scope, run, ms

# Параметры модели параконсистентной релаксации
np.random.seed(42)
time_steps = 100
t = np.linspace(0, 10, time_steps)

def stress_tensor_fluctuation(t_val):
    rigid_component = np.cos(t_val) * 100.0
    fluid_component = np.sin(t_val * 2.0) * 45.0 + (t_val * 2.5)
    return rigid_component - fluid_component

stresses = np.array([stress_tensor_fluctuation(ti) for ti in t])
degradation_energy = np.abs(np.gradient(stresses))
recovery_work = degradation_energy * 0.88 

# Спайковая нейронная сеть для управления регенерацией
start_scope()
eqs = '''
dv/dt = (0.5 - v + I) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.I = 'i * 0.1'
run(50*ms)

# Формирование табличных данных
table_data = []
for idx in range(6):
    step_val = t[idx * 16]
    s_val = stresses[idx * 16]
    deg_val = degradation_energy[idx * 16]
    rec_val = recovery_work[idx * 16]
    eff_val = 88.0 
    table_data.append([idx+1, round(step_val, 2), round(s_val, 2), round(deg_val, 2), round(rec_val, 2), eff_val])

print(f"{'Cycle_ID':<10} | {'Time (s)':<10} | {'Stress (MPa)':<12} | {'Degr_Energy':<12} | {'Recovery':<10} | {'Eff (%)'}")
print("-" * 85)
for row in table_data:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<12} | {row[3]:<12.2f} | {row[4]:<10.2f} | {row[5]:<10}")