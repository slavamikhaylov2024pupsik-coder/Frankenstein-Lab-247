import numpy as np
from scipy.integrate import odeint

def system_dynamics(state, t, p):
    """
    Моделирование системы: 
    x[0] - концентрация поляронов (энергия)
    x[1] - степень структурной деградации (fluidity)
    x[2] - целостность решетки (rigidity)
    """
    polaron_density, degradation, rigidity = state
    
    # Параметры из D1, D2, D3
    k_trap = p['k_trap']      # Скорость захвата поляронов (TiO2)
    k_rec = p['k_rec']        # Скорость восстановления (Alkaloid flux)
    k_deg = p['k_deg']        # Коэффициент деградации от энергии
    gamma = p['gamma']        # Самовосстановление структуры
    
    # Динамика: поляроны растут от света, но вызывают деградацию
    d_polaron = k_trap * (1 - polaron_density) - k_deg * polaron_density * rigidity
    # Деградация снижает жесткость, но создает поток для восстановления
    d_degradation = k_deg * polaron_density - k_rec * degradation
    # Жесткость падает от деградации, но восстанавливается при метаболическом цикле
    d_rigidity = gamma * (1 - rigidity) - 0.5 * degradation * rigidity
    
    return [d_polaron, d_degradation, d_rigidity]

# Параметры симуляции
params = {
    'k_trap': 0.85, 
    'k_rec': 0.4, 
    'k_deg': 0.15, 
    'gamma': 0.2
}

t = np.linspace(0, 100, 1000)
initial_state = [0.1, 0.0, 1.0]
solution = odeint(system_dynamics, initial_state, t, args=(params,))

# Формирование таблицы результатов
header = ["Time (s)", "Polaron Density", "Degradation State", "Structural Rigidity", "System Efficiency (%)", "Stability Index"]
rows = []
indices = [0, 200, 400, 600, 800, 999]

for idx in indices:
    p_dens = solution[idx, 0]
    deg = solution[idx, 1]
    rig = solution[idx, 2]
    # Эффективность < 95% (учет энтропии деградации)
    eff = (p_dens * rig / (p_dens + deg + 0.01)) * 94.5 
    stab = rig * (1 - deg)
    rows.append([f"{t[idx]:.1f}", f"{p_dens:.4f}", f"{deg:.4f}", f"{rig:.4f}", f"{eff:.2f}", f"{stab:.4f}"])

print(f"{' | '.join(header)}")
print("-" * 110)
for row in rows:
    print(f"{' | '.join(row)}")

# Молекулярная структура алкалоидного буфера (SMILES)
# Mitragynine-like scaffold: 
# SMILES = "CO[C@H]1C[C@@H](C2=C(N1)C3=CC=CC=C3C2=C[C@H](C(=O)OC)OC)CC"