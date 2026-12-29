import numpy as np
from scipy.integrate import solve_ivp

# Параметры физической модели паранепротиворечивой деградации
b = 2.86e-10  # Вектор Бюргерса (м)
chi = 1.0     # Коэффициент захвата
rho_init = 1e12 # Начальная плотность дислокаций (м^-2)

def degradation_cycle(t, y):
    rho, V_schottky, H_trap = y
    # A и не-A одновременно: рост дислокаций (жесткость) ведет к деградации (вакансии)
    d_rho = 1e14 * np.sin(t) - 5e3 * rho
    d_V = 1e-4 * rho - 1e-2 * V_schottky
    d_H = 0.5 * d_rho * b - 2e-3 * H_trap
    return [d_rho, d_V, d_H]

t_span = (0, 10)
t_eval = np.linspace(0, 10, 7)
sol = solve_ivp(degradation_cycle, t_span, [rho_init, 1e-3, 1e-4], t_eval=t_eval)

# Формирование таблицы результатов без pandas
headers = ["Time_s", "Dislocation_Density_m2", "Schottky_Vacancies", "Hydrogen_Trap_mol", "Efficiency_pct", "State"]
rows = []

for i, time in enumerate(sol.t):
    r = sol.y[0][i]
    v = sol.y[1][i]
    h = sol.y[2][i]
    # Эффективность цикла (ограничена < 95% из-за диссипации деградации)
    efficiency = float(np.clip(85.0 - 10.0 * np.exp(-time/5.0) + (v * 1e3), 10.0, 94.5))
    row = [
        f"{time:.2f}",
        f"{r:.2e}",
        f"{v:.4e}",
        f"{h:.4e}",
        f"{efficiency:.2f}",
        "Rigid+Fluid" if i % 2 == 0 else "Degrading+Powered"
    ]
    rows.append(row)

# Печать таблицы в консоль
col_widths = [max(len(str(val)) for val in col) for col in zip(*(rows + [headers]))]
header_str = "  ".join(h.ljust(w) for h, w in zip(headers, col_widths))
print(header_str)
print("-" * len(header_str))
for row in rows:
    print("  ".join(val.ljust(w) for val, w in zip(row, col_widths)))