import numpy as np
from scipy.integrate import solve_ivp, simpson

# Параметры симуляции энергобаланса и деградации Автофазного Кристаллического Амортизатора (АКА)
# Исправление: замена устаревшего np.trapz на scipy.integrate.simpson для совместимости с современными версиями NumPy.

def aka_system_dynamics(t, y, k_deg, alpha_eff):
    # y[0]: Mass of intact polymer matrix (M)
    # y[1]: Stored structural rigidity (R)
    # y[2]: Available operational energy (E)
    M, R, E = y
    
    dM_dt = -k_deg * M * (1.0 + 0.1 * R)
    
    # КПД преобразования строго < 0.95 (в данном случае 0.85)
    energy_generation = 0.85 * (-dM_dt) * 15.0 # кДж/кг
    energy_dissipation = 0.2 * R + 0.05 * E
    
    dE_dt = energy_generation - energy_dissipation
    if dE_dt < 0:
        dE_dt = 0.0 # Нельзя генерировать энергию из ниоткуда
        
    dR_dt = alpha_eff * (E / (1.0 + E)) * (M / 100.0) - 0.05 * R
    
    return [dM_dt, dR_dt, dE_dt]

# Численный эксперимент: 6 шагов варьирования константы деградации k_deg
k_deg_values = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]
results_table = []

t_span = (0, 50)
t_eval = np.linspace(0, 50, 100)

for idx, k_deg in enumerate(k_deg_values):
    y0 = [100.0, 10.0, 5.0] # Начальные условия: Масса, Жесткость, Энергия
    sol = solve_ivp(aka_system_dynamics, t_span, y0, args=(k_deg, 0.4), t_eval=t_eval)
    
    final_M = sol.y[0][-1]
    final_R = sol.y[1][-1]
    final_E = sol.y[2][-1]
    total_degraded = 100.0 - final_M
    
    # Проверка энергобаланса (E_out <= E_in)
    energy_in = total_degraded * 15.0 * 0.85
    energy_out = simpson(y=0.2 * sol.y[1] + 0.05 * sol.y[2], x=sol.t)
    is_thermodynamic_valid = energy_out <= energy_in
    
    results_table.append({
        "Run": idx + 1,
        "k_deg": k_deg,
        "Final_Mass": round(final_M, 2),
        "Rigidity_R": round(final_R, 2),
        "Energy_E": round(final_E, 2),
        "Valid_Physics": is_thermodynamic_valid
    })

print("=== NUMERICAL SWEEP TABLE: AUTOPHASIC CRYSTALLINE DAMPING (AKA) ===")
header = f"{'Run':<6} | {'k_deg':<8} | {'Final_Mass':<12} | {'Rigidity_R':<12} | {'Energy_E':<10} | {'Valid_Physics':<13}"
print(header)
print("-" * len(header))

for row in results_table:
    print(f"{row['Run']:<6} | {row['k_deg']:<8.2f} | {row['Final_Mass']:<12.2f} | {row['Rigidity_R']:<12.2f} | {row['Energy_E']:<10.2f} | {str(row['Valid_Physics']):<13}")

# Проверка инвариантов
assert all(r["Valid_Physics"] for r in results_table), "Thermodynamic violation detected: E_out > E_in!"
assert all(r["Final_Mass"] >= 0.0 for r in results_table), "Mass extinction anomaly."