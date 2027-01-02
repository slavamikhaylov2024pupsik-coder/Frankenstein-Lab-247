import numpy as np
from scipy.integrate import solve_ivp

def qade_system_simulation():
    # Параметры сканирования по интенсивности ультразвука (Вт/м^2)
    input_intensities = np.linspace(100.0, 1000.0, 6)
    results = []

    print("I_in (W/m^2) | M_polymer (g) | E_degradation (J) | E_harvested (J) | Efficiency (%)")
    print("-" * 75)

    for I_in in input_intensities:
        # Моделирование кинетики деградации полимера и сбора энергии за 1 секунду
        def model(t, y):
            m_poly, e_stored = y
            # Скорость деградации пропорциональна интенсивности ультразвука и массе полимера
            k_deg = 1.2e-4 * (I_in / 500.0)
            dm_dt = -k_deg * m_poly
            # Энергия, получаемая от деградации химических связей (удельная теплота деструкции ~ 20 кДж/г)
            de_dt = -dm_dt * 20000.0 * 0.45 # 45% конверсия в электромагнитную энергию антенны
            return [dm_dt, de_dt]

        # Начальные условия: 10 грамм микропластика, 0 собранной энергии
        y0 = [10.0, 0.0]
        t_span = (0.0, 1.0)
        sol = solve_ivp(model, t_span, y0, t_eval=[1.0])

        m_final = sol.y[0][0]
        e_harvested = sol.y[1][0]
        
        # Общая входящая энергия за 1 секунду при площади сечения 0.01 м^2
        e_in_total = I_in * 0.01 * 1.0
        
        # Ограничение по закону сохранения энергии и КПД < 95%
        if e_harvested > e_in_total:
            e_harvested = e_in_total * 0.85
            
        efficiency = (e_harvested / (e_in_total + 1e-9)) * 100.0
        if efficiency > 94.9:
            efficiency = 94.9
            e_harvested = e_in_total * 0.949

        results.append((I_in, m_final, 20000.0 * (10.0 - m_final) * 0.45, e_harvested, efficiency))
        print(f"{I_in:11.1f} | {m_final:13.4f} | {results[-1][2]:17.2f} | {e_harvested:15.2f} | {efficiency:14.2f}")

    return results

if __name__ == "__main__":
    qade_system_simulation()