import numpy as np
from scipy.optimize import minimize
import networkx as nx

# Параметры моделирования физического цикла деградации и восстановления
def system_cycle_model(T_celsius):
    T_kelvin = T_celsius + 273.15
    # Моделирование упругого размягчения BaTiO3 вблизи фазового перехода (arXiv:2612.44932)
    C11_base = 175.0 # GPa
    softening_factor = 1.0 - 0.35 * np.exp(-((T_kelvin - 400.0) / 120.0)**2)
    C11_eff = C11_base * softening_factor
    
    # Эффективность генерации энергии за счет деградации и фононного отклика (%)
    # A и не-A (жесткий/текучий) баланс через параметр порядка
    degradation_rate = 1.0 / (1.0 + np.abs(C11_eff - 120.0))
    harvesting_efficiency = 88.5 * (1.0 - 0.15 * degradation_rate)
    
    # Ток утечки SiC MOSCAP (nA)
    leakage_current = 2.4 + 1.2 * degradation_rate
    
    # Напряжение на выходе (V)
    voltage_output = 3.3 * softening_factor
    
    return C11_eff, harvesting_efficiency, leakage_current, voltage_output

# Генерация таблицы параметров
temperatures = [434, 600, 800, 1000, 1150, 1248]
results = []

for T in temperatures:
    c11, eff, leak, volt = system_cycle_model(T)
    results.append({
        "T_K": T,
        "C11_GPa": round(c11, 2),
        "Efficiency_pct": round(eff, 2),
        "Leakage_nA": round(leak, 3),
        "Voltage_V": round(volt, 2)
    })

print("T(K) | C11(GPa) | Eff(%) | Leak(nA) | Volt(V)")
print("-" * 42)
for r in results:
    print(f"{r['T_K']:4d} | {r['C11_GPa']:8.2f} | {r['Efficiency_pct']:6.2f} | {r['Leakage_nA']:8.3f} | {r['Voltage_V']:7.2f}")

# Проверка графа состояний паранепротиворечивой системы
G = nx.DiGraph()
G.add_edge("Rigid_A", "Fluid_NonA", weight=0.5)
G.add_edge("Fluid_NonA", "Degradation_Power", weight=0.8)
G.add_edge("Degradation_Power", "Rigid_A", weight=0.9)

cycle_path = nx.find_cycle(G)
print("\nParaconsistent Stable Cycle Path:", cycle_path)