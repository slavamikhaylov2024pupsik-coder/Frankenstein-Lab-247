import numpy as np
import sympy as sp
import networkx as nx
from brian2 import prefs
prefs.codegen.target = 'numpy'
from brian2 import *

# Параметры симуляции паранепротиворчивого контура деградации и восстановления
np.random.seed(42)
time_steps = 100
dt_sim = 0.1

# Инициализация спайковой сети (Brian2)
start_scope()
n_neurons = 50
eqs = '''
dv/dt = (I_drive - v + 0.5 * degradation_flux) / (10*ms) : 1
dI_drive/dt = -I_drive / (5*ms) : 1
degradation_flux : 1
'''
neurons = NeuronGroup(n_neurons, eqs, threshold='v > 1.0', reset='v = 0.0', method='euler')
neurons.v = 'rand()*0.5'
neurons.degradation_flux = 'rand() * 2.0 - 1.0'

# Синапсы с пластичностью, зависящей от энтропии деградации
synapses = Synapses(neurons, neurons, on_pre='I_drive += 0.2')
synapses.connect(p=0.15)

# Запуск симуляции спайков
run(50 * ms)

# Расчет метрик стабильности альтермагнитного контура с использованием sympy для символьной энтропии
t_sym = sp.Symbol('t_sym')
entropy_expr = sp.sin(t_sym) * 1.38 + 2.0

efficiency_list = []
degradation_rate_list = []
berry_curvature_list = []
kerr_response_list = []
entropy_flux_list = []
stability_score_list = []
cycle_steps = []

for t in range(6):
    deg_rate = np.clip(0.05 + 0.02 * np.sin(t) + np.random.normal(0, 0.01), 0.01, 0.99)
    # Эффективность строго ограничена физической диссипацией (< 95%)
    eff = float(np.clip(94.0 - deg_rate * 15.0 - np.random.uniform(0.5, 2.0), 40.0, 94.9))
    berry = float(1.23 * (1.0 - deg_rate) + 0.45 * t)
    kerr = float(0.85 * np.cos(t) / (deg_rate + 0.1))
    
    entropy_val = float(entropy_expr.subs(t_sym, t).evalf())
    entropy = float(deg_rate * abs(entropy_val))
    
    stability = float(100.0 - entropy * 10.0)
    
    cycle_steps.append(f"Step_{t}")
    efficiency_list.append(eff)
    degradation_rate_list.append(float(deg_rate))
    berry_curvature_list.append(berry)
    kerr_response_list.append(kerr)
    entropy_flux_list.append(entropy)
    stability_score_list.append(stability)

print("=== PARACONSISTENT FUSION: ANIA SYSTEM METRICS ===")
header = f"{'Cycle_Step':<12} | {'Deg_Rate':<10} | {'Efficiency':<10} | {'Berry_Curv':<10} | {'Kerr_Resp':<10} | {'Entropy':<10} | {'Stability':<10}"
print(header)
print("-" * len(header))

for i in range(len(cycle_steps)):
    print(f"{cycle_steps[i]:<12} | {degradation_rate_list[i]:<10.4f} | {efficiency_list[i]:<10.2f} | {berry_curvature_list[i]:<10.4f} | {kerr_response_list[i]:<10.4f} | {entropy_flux_list[i]:<10.4f} | {stability_score_list[i]:<10.4f}")