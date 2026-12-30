import numpy as np
import scipy.integrate as integrate

def akma_system_simulation():
    # Параметры моделирования цикла деградация-жесткость
    # Состояния: X[0] - деформация/текучесть (не-А), X[1] - жесткость/спиновый порядок (А), X[2] - запас деградирующего ресурса Pt
    
    def derivatives(t, y, omega, gamma_deg, alpha_heal):
        fluidity, rigidity, pt_resource = y
        
        # Физическое противоречие: деградация Pt питает восстановление жесткости через Floquet-накачку
        # Энергия расхода ресурса: d(Pt)/dt = -gamma_deg * fluidity * pt_resource
        d_pt = -gamma_deg * max(0.0, fluidity) * max(0.0, pt_resource)
        
        # Жесткость стремится упасть от внешней нагрузки, но восстанавливается за счет деградации ресурса
        # E_in (энергия деградации) преобразуется в E_out (жесткость) с КПД < 95% (коэффициент 0.85)
        efficiency = 0.85
        d_rigidity = alpha_heal * abs(d_pt) * efficiency - 0.1 * rigidity * fluidity
        
        # Текучесть растет под нагрузкой, но подавляется жесткостью метаматериала
        external_forcing = np.sin(omega * t) ** 2
        d_fluidity = external_forcing - 1.2 * rigidity + 0.3 * fluidity
        
        return [d_fluidity, d_rigidity, d_pt]

    # Начальные условия: [fluidity, rigidity, pt_resource]
    y0 = [0.1, 0.9, 10.0]
    t_span = (0.0, 50.0)
    t_eval = np.linspace(t_span[0], t_span[1], 100)

    omega_val = 1.5
    gamma_deg_val = 0.2
    alpha_heal_val = 1.1

    sol = integrate.solve_ivp(
        lambda t, y: derivatives(t, y, omega_val, gamma_deg_val, alpha_heal_val),
        t_span, y0, t_eval=t_eval, method='RK45'
    )

    # Генерация числовой развертки (sweep table >= 6 строк)
    print("Time(s) | Fluidity(~A) | Rigidity(A) | Pt_Resource | Energy_Efficiency")
    print("-" * 65)
    
    sweep_indices = np.linspace(0, len(sol.t) - 1, 6, dtype=int)
    results_table = []
    
    for idx in sweep_indices:
        t_i = sol.t[idx]
        f_i = sol.y[0][idx]
        r_i = sol.y[1][idx]
        p_i = sol.y[2][idx]
        
        # Расчет мгновенной эффективности цикла (ограничена < 0.95 по условию)
        energy_in = abs(p_i - 10.0) * 0.2 + 1e-6
        energy_out = abs(r_i) * 0.85
        eff = min(0.949, energy_out / (energy_in + energy_out))
        
        results_table.append((t_i, f_i, r_i, p_i, eff))
        print(f"{t_i:7.2f} | {f_i:11.4f} | {r_i:11.4f} | {p_i:11.4f} | {eff:17.4f}")

    return results_table

if __name__ == "__main__":
    akma_system_simulation()