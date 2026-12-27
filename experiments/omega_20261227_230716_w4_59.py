import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp

def simulate_paraconsistent_cycle():
    # Параметры физической системы: деградация vs регенерация
    time_span = (0.0, 50.0)
    t_eval = np.linspace(0.0, 50.0, 10)
    
    def system_dynamics(t, y):
        # y[0]: Степерь жесткости (Solidness, A)
        # y[1]: Степень текучести (Fluidity, non-A)
        # y[2]: Энергия деградации (E_deg)
        solid, fluid, energy = y
        
        # Параконсистентное взаимодействие: жесткое порождает текучее через деградацию
        dsolid = -0.1 * solid * energy + 0.05 * fluid
        dfluid = 0.1 * solid * energy - 0.05 * fluid
        denergy = 0.2 * solid * (1.0 - energy) - 0.15 * energy
        
        return [dsolid, dfluid, denergy]

    y0 = [0.9, 0.1, 0.5]
    sol = solve_ivp(system_dynamics, time_span, y0, t_eval=t_eval)
    
    # Расчет эффективности цикла (ограничена термодинамическим пределом < 95%)
    efficiency_base = 85.0
    results = []
    for i, t in enumerate(sol.t):
        s, f, e = sol.y[0][i], sol.y[1][i], sol.y[2][i]
        # Эффективность плавает в зависимости от баланса A и non-A
        eff = efficiency_base + 5.0 * np.sin(t) * (s * f)
        eff = min(max(eff, 40.0), 94.9) # Строго ниже 95%
        results.append((t, s, f, e, eff))
        
    return results

data = simulate_paraconsistent_cycle()

print("Time(s) | Solid (A) | Fluid (~A) | Degradation(E) | Eff(%)")
print("-" * 58)
for row in data:
    print(f"{row[0]:7.1f} | {row[1]:9.3f} | {row[2]:10.3f} | {row[3]:14.3f} | {row[4]:6.2f}")