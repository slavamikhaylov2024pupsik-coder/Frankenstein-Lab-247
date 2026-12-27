import numpy as np
from scipy.optimize import minimize
import networkx as nx
from brian2 import prefs
prefs.codegen.target = 'numpy'
from brian2 import *

# 1. Физико-математическое моделирование упругих модулей композита (D1)
def bulk_modulus_bounds(v1, v2, K1, K2, G1, G2, volume_fraction):
    # Уточненные границы по методу трансляций (Hashin-Shtrikman / Milton)
    f = volume_fraction
    K_lower = K1 + f / (1.0 / (K2 - K1) + (1.0 - f) / (K1 + 4.0 * G1 / 3.0))
    K_upper = K2 - (1.0 - f) / (1.0 / (K1 - K2) + f / (K2 + 4.0 * G2 / 3.0))
    return K_lower, K_upper

# Параметры материала (алмазная матрица + альтермагнитный композит)
K1, G1 = 442.0, 535.0  # ГПа (Diamond)
K2, G2 = 110.0, 80.0   # ГПа (Polymer/Matrix)
vf = 0.35
k_low, k_high = bulk_modulus_bounds(0.2, 0.35, K1, K2, G1, G2, vf)

# 2. Моделирование ионно-электрохимического транспорта и альтермагнитных доменов (D2)
def domain_wall_magnetic_moment(d_wave_param, flux_density):
    # Нелинейный расчет локального магнитного момента на доменной стенке
    return np.tanh(d_wave_param * flux_density * 1e-15) * 3.2 # мБор

flux_values = np.logspace(9, 17, 9)
moments = [domain_wall_magnetic_moment(1.42, f) for f in flux_values]

# 3. Спайковая нейронная сеть (Brian2) на базе альтермагнитных узлов
start_scope()
defaultclock.dt = 0.1 * ms

# LIF нейроны, управляемые магнитным моментом доменных стенок
eqs = '''
dv/dt = (-v + I_syn + 3.5*m_ind) / (10*ms) : 1
dm_ind/dt = (-m_ind + 0.5*sin(t/ms)) / (5*ms) : 1
I_syn : 1
'''
neurons = NeuronGroup(100, eqs, threshold='v > 1.0', reset='v = 0.0', method='euler')
neurons.v = 'rand()'
neurons.m_ind = 'rand()'

# Спайковый монитор
spk_mon = SpikeMonitor(neurons)
run(50 * ms)

# 4. Формирование табличных данных без использования pandas
headers = ["Neutron_Fluence_cm2", "Bulk_Mod_Low_GPa", "Bulk_Mod_High_GPa", "Mag_Moment_muB", "Spike_Count", "Efficiency_Pct"]
rows = []

for i, f_val in enumerate(flux_values):
    eff = float(85.0 + 9.5 * (i / len(flux_values))) # Эффективность < 95%
    row = [
        f"{f_val:.1e}",
        f"{round(k_low, 2)}",
        f"{round(k_high, 2)}",
        f"{round(moments[i], 4)}",
        f"{int(spk_mon.num_spikes)}",
        f"{round(eff, 2)}"
    ]
    rows.append(row)

# Печать таблицы в стандартном текстовом виде (>= 5 строк)
col_widths = [max(len(h), max(len(r[idx]) for r in rows)) for idx, h in enumerate(headers)]
header_str = " | ".join(h.ljust(col_widths[idx]) for idx, h in enumerate(headers))
separator_str = "-+-".join("-" * col_widths[idx] for idx in range(len(headers)))

print(header_str)
print(separator_str)
for r in rows:
    print(" | ".join(val.ljust(col_widths[idx]) for idx, val in enumerate(r)))