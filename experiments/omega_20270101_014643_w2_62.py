import numpy as np
from scipy.integrate import solve_ivp

def simulate_paraconsistent_cycle():
    # Параметры модели: связанная энергия деградации, вязкость, упругость
    k_deg = 0.045
    k_regen = 0.030
    viscosity_base = 150.0
    
    # Система дифференциальных уравнений: 
    # y[0] - доля жесткой фазы (A)
    # y[1] - доля текучей фазы (¬A)
    # y[2] - накопленная механическая энергия (Дж)
    def system(t, y):
        rigidity, fluidity, energy = y
        # Парадокс: разрушение (deg) порождает работу, регенерация возвращает жесткость
        d_rigidity = -k_deg * rigidity * fluidity + k_regen * fluidity
        d_fluidity = k_deg * rigidity * fluidity - k_regen * fluidity
        
        # Энергетический баланс (E_out <= E_in)
        power_in = k_deg * rigidity * 10.0
        power_out = 0.85 * power_in # КПД 85% (< 95%)
        d_energy = power_in - power_out
        
        return [d_rigidity, d_fluidity, d_energy]

    t_span = (0.0, 50.0)
    t_eval = np.linspace(0.0, 50.0, 6)
    y0 = [0.8, 0.2, 0.0]
    
    sol = solve_ivp(system, t_span, y0, t_eval=t_eval)
    
    print(" Параметрический скан цикла (A & ¬A Fusion) ")
    print(" Время(с) | Жесткость(A) | Текучесть(¬A) | Энергия(Дж) | Эффективность ")
    print("-" * 65)
    
    for i in range(len(sol.t)):
        t = sol.t[i]
        rig = sol.y[0][i]
        flu = sol.y[1][i]
        eng = sol.y[2][i]
        eff = 85.0 if i > 0 else 0.0
        print(f" {t:8.1f} | {rig:12.4f} | {flu:13.4f} | {eng:11.4f} | {eff:10.1f}%")

if __name__ == "__main__":
    simulate_paraconsistent_cycle()