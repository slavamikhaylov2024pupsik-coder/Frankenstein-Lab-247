import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

def simulate_paraconsistent_cycle():
    # Параметры модели: деградация vs самовосстановление
    # Состояние: [X_structural_integrity (0-1), P_gas_pressure (MPa), V_fluid_flow (mL/s)]
    def odes(t, y):
        integrity, pressure, flow = y
        # Физическое противоречие: деградация ($-k_1$) подпитывает давление ($+k_2 \cdot (1 - integrity)$)
        deg_rate = 0.05 * integrity
        gas_generation = 0.12 * (1.0 - integrity) * pressure
        healing_rate = 0.08 * flow * integrity
        
        d_integrity = -deg_rate + healing_rate
        d_pressure = gas_generation - 0.1 * flow
        d_flow = 0.5 * pressure - 0.2 * flow
        
        return [d_integrity, d_pressure, d_flow]

    y0 = [0.95, 0.5, 0.1]
    t_span = (0, 50)
    t_eval = np.linspace(0, 50, 7)
    
    sol = solve_ivp(odes, t_span, y0, t_eval=t_eval)
    
    # Расчет эффективности цикла (ограничена термодинамически < 95%)
    efficiencies = []
    for i in range(len(sol.t)):
        integrity = sol.y[0][i]
        pressure = sol.y[1][i]
        # Эффективность зависит от баланса жесткости (integrity) и текучести (flow)
        eff = min(92.5, 40.0 + 50.0 * integrity * (1.0 / (1.0 + abs(pressure - 1.0))))
        efficiencies.append(eff)

    print("Step | Integrity | Pressure (MPa) | Flow (mL/s) | Eff (%)")
    print("-" * 55)
    for idx, t_val in enumerate(sol.t):
        integ = sol.y[0][idx]
        press = sol.y[1][idx]
        flw = sol.y[2][idx]
        eff = efficiencies[idx]
        print(f"{t_val:4.1f} | {integ:9.4f} | {press:14.4f} | {flw:11.4f} | {eff:7.2f}")

if __name__ == "__main__":
    simulate_paraconsistent_cycle()