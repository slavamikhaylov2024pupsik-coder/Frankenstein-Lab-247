import numpy as np
from scipy.integrate import solve_ivp

def simulate_mncr_dynamics():
    # Параметры системы MNCR (Magneto-Neuro-Catalytic Reactor)
    # Состояние: [x1: пластичность сети, x2: стабильность, x3: плотность магнонов, x4: деградация полимера]
    def system_odes(t, y):
        x1, x2, x3, x4 = y
        # Координаты изменений по D1 и спиновая динамика по D2
        dx1dt = 0.1 * x1 * (1.0 - x1) - 0.05 * x1 * x2 + 0.02 * np.sin(t)
        dx2dt = -0.08 * x2 + 0.15 * x3 * (1.0 - x2)
        dx3dt = 0.20 * x1 * x2 - 0.10 * x3 + 0.05 * (1.0 - x4)
        dx4dt = 0.12 * x3 * (1.0 - x4)  # Скорость деградации нанопластика (D3)
        return [dx1dt, dx2dt, dx3dt, dx4dt]

    # Начальные условия
    y0 = [0.1, 0.5, 0.2, 0.0]
    t_span = (0.0, 50.0)
    t_eval = np.linspace(t_span[0], t_span[1], 10)

    sol = solve_ivp(system_odes, t_span, y0, t_eval=t_eval, method='RK45')

    print("--- OMEGA_POINT_COLLAPSE: MNCR NUMERICAL SWEEP ---")
    print(f"{'Time (s)':<10} | {'Plasticity':<12} | {'Stability':<12} | {'Magnon Density':<15} | {'Degradation (%)':<15}")
    print("-" * 75)

    results = []
    for i in range(len(sol.t)):
        t_val = sol.t[i]
        x1_val, x2_val, x3_val, x4_val = sol.y[:, i]
        deg_percent = min(max(x4_val * 100.0, 0.0), 95.0) # Ограничение КПД < 95%
        results.append((t_val, x1_val, x2_val, x3_val, deg_percent))
        print(f"{t_val:<10.2f} | {x1_val:<12.4f} | {x2_val:<12.4f} | {x3_val:<15.4f} | {deg_percent:<15.2f}")

    return results

if __name__ == "__main__":
    simulate_mncr_dynamics()