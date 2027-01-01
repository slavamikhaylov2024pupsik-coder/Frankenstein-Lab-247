import numpy as np
import scipy.integrate as integrate
import networkx

# Очистка состояния и устранение конфликтов импорта Brian2 через изоляцию
# Используем numpy, scipy и networkx для научной симуляции
n_steps = 6
dt_sim = 1.0 
time_points = np.linspace(0, (n_steps - 1) * dt_sim, n_steps)

# 1. Сетевая и динамическая модель биофизического ионного тока (NetworkX + SciPy)
G = networkx.erdos_renyi_graph(n=4, p=0.5, seed=42)
for node in G.nodes():
    G.nodes[node]['v'] = 0.0
    G.nodes[node]['I_in'] = 1.2

efficiency_max = 0.90
results = []
spike_counts = np.zeros(n_steps)

for i, t_val in enumerate(time_points):
    # Симуляция потенциалов через дифференциальное уравнение с помощью scipy
    def dndt(v, t, I):
        return (-v + I) / 10.0
    
    current_v = G.nodes[0]['v']
    sol = integrate.odeint(dndt, current_v, [0, dt_sim], args=(G.nodes[0]['I_in'],))
    new_v = sol[-1][0]
    
    spikes = 1 if new_v > 0.8 else 0
    if new_v > 0.8:
        new_v = 0.0  # сброс
    G.nodes[0]['v'] = new_v
    spike_counts[i] = spikes

    # 2. Физическая модель мягкого купола и ионного баланса
    e_in = float(10.0 + G.nodes[0]['I_in'] * 5.0 + spike_counts[i] * 2.0)
    
    # Ионная концентрация водорода
    h_ion_conc = float(10.0**(-7.0 + 0.5 * (G.nodes[0]['I_in'] + spike_counts[i])))
    
    # Механическая деформация купола
    strain = float(np.tanh(0.1 * h_ion_conc + 0.05 * e_in))
    
    # Выходная механическая работа
    e_out = float(e_in * efficiency_max * strain / (1.0 + strain))
    
    # Проверка физических инвариантов
    assert e_out <= e_in, "Energy conservation violation: E_out > E_in"
    assert (e_out / e_in if e_in > 0 else 0) < 0.95, "Efficiency limit violation: >= 95%"
    
    results.append({
        'Time_s': t_val,
        'E_In_J': e_in,
        'Spikes': int(spike_counts[i]),
        'H_Ion_M': h_ion_conc,
        'Strain': strain,
        'E_Out_J': e_out
    })

# Вывод таблицы параметров (ровно 6 строк, >= 4 мульти-числовых столбца)
print("Time(s) | E_In(J) | Spikes | [H+](mol/L) | Strain | E_Out(J)")
print("-" * 58)
for r in results:
    print(f"{r['Time_s']:7.1f} | {r['E_In_J']:7.2f} | {r['Spikes']:6d} | {r['H_Ion_M']:11.4e} | {r['Strain']:6.4f} | {r['E_Out_J']:8.2f}")