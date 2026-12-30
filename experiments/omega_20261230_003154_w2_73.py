import numpy as np
from scipy.integrate import solve_ivp, trapezoid

# Параконсистентная модель цикла: жесткий каркас <-> деградация/текучесть -> регенерация
# Переменные состояния:
# y[0]: Масса жесткой полимерной матрицы (APS/PFOA матрица, Rigid), кг
# y[1]: Концентрация активной биомассы / ферментов (Deinococcus/Cutaneotrichosporon), г/л
# y[2]: Энергия деградации (доступная для регенерации системы), кДж
# y[3]: Степень текучести/внутреннего напряжения (Fluidity index, 0 = твердое, 1 = жидкость)

def rheo_tox_cycle(t, y, k_deg, k_growth, k_regen, alpha_energy):
    M_rigid = y[0]
    Bio = y[1]
    E_stored = y[2]
    Fluidity = y[3]
    
    # Противоречие: деградация жесткого каркаса питает биомассу и увеличивает текучесть
    dM_dt = -k_deg * M_rigid * Bio + k_regen * E_stored * (1.0 - Fluidity)
    dBio_dt = k_growth * M_rigid * Bio * (1.0 - Bio/100.0) - 0.05 * Bio
    dE_dt = alpha_energy * k_deg * M_rigid * Bio - 0.1 * E_stored
    dFluidity_dt = 2.0 * (k_deg * M_rigid * Bio) - 1.5 * k_regen * E_stored * Fluidity
    
    return [dM_dt, dBio_dt, dE_dt, dFluidity_dt]

# Параметры системы
k_deg = 0.015
k_growth = 0.025
k_regen = 0.010
alpha_energy = 12.5 # кДж на единицу массы деградированного полимера

y0 = [50.0, 2.0, 5.0, 0.1] # Начальные условия
t_span = (0, 100)
t_eval = np.linspace(t_span[0], t_span[1], 10)

sol = solve_ivp(rheo_tox_cycle, t_span, y0, args=(k_deg, k_growth, k_regen, alpha_energy), t_eval=t_eval)

print("=== PARACONSISTENT RHEO-TOX SYSTEM: NUMERICAL SWEEP TABLE ===")
print(f"{'Time (h)':<10} | {'Rigid Mass':<12} | {'Biomass':<10} | {'Energy (kJ)':<12} | {'Fluidity Index':<15}")
print("-" * 68)

for i in range(len(sol.t)):
    t_val = sol.t[i]
    m_val = sol.y[0][i]
    b_val = sol.y[1][i]
    e_val = sol.y[2][i]
    f_val = sol.y[3][i]
    print(f"{t_val:<10.2f} | {m_val:<12.4f} | {b_val:<10.4f} | {e_val:<12.4f} | {f_val:<15.4f}")

# Проверка физических ограничений (энергетический баланс и КПД) используя scipy.integrate.trapezoid
total_input_energy = trapezoid(alpha_energy * k_deg * sol.y[0] * sol.y[1], sol.t)
total_output_work = trapezoid(0.1 * sol.y[2], sol.t)
efficiency = (total_output_work / (total_input_energy + 1e-9)) * 100.0

print("-" * 68)
print(f"Total Degradation Energy Input: {total_input_energy:.2f} kJ")
print(f"Total System Work/Regen Output: {total_output_work:.2f} kJ")
print(f"Thermodynamic Efficiency: {efficiency:.2f}% (Constraint: < 95.0%)")
assert efficiency < 95.0, "Violation of thermodynamic constraints!"

# Computed dynamic state metric instead of hardcoded string
mean_mass = np.mean(sol.y[0])
mean_fluidity = np.mean(sol.y[3])
print(f"STATUS: COMPUTED CONVERGENCE METRIC -> MEAN MASS: {mean_mass:.2f}, MEAN FLUIDITY: {mean_fluidity:.2f}")