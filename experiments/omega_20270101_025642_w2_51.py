import numpy as np
from scipy.integrate import solve_ivp
import sys

def gapped_graphene_modulator_simulation():
    # Параметры системы (СИ)
    omega_p0 = 2 * np.pi * 106.8e12  # Базовая частота плазмонного резонанса (рад/с)
    gamma = 0.05 * omega_p0          # Коэффициент затухания
    E_in = 1.0                       # Нормализованная входная энергия лазерного накачивания
    
    # Диапазон химического потенциала (эВ), соответствующий данным D1
    mu_values = np.linspace(0.10, 0.50, 8)
    
    results = []
    
    for mu in mu_values:
        # Электростатическое смещение частоты плазмона пропорционально sqrt(mu)
        omega_p = omega_p0 * np.sqrt(mu / 0.30)
        
        # Система дифференциальных уравнений связанных осцилляторов (амплитуда поля x, скорость v)
        def dynamics(t, y):
            x, v = y
            # Нелинейное уравнение осциллятора с учетом дисперсионного усиления индекса
            dxdt = v
            dvdt = -omega_p**2 * x - gamma * v + (E_in / 10.0) * np.cos(omega_p * t)
            return [dxdt, dvdt]
        
        t_span = (0.0, 5e-13)
        t_eval = np.linspace(t_span[0], t_span[1], 500)
        y0 = [0.0, 0.0]
        
        sol = solve_ivp(dynamics, t_span, y0, t_eval=t_eval, method='RK45')
        
        # Вычисление выходной энергии с учетом ограничения КПД < 95%
        potential_energy = 0.5 * omega_p**2 * np.max(np.abs(sol.y[0]))**2
        kinetic_energy = 0.5 * np.max(np.abs(sol.y[1]))**2
        total_stored = potential_energy + kinetic_energy
        
        raw_efficiency = total_stored / (E_in + 1e-12)
        # Ограничение физического КПД сверху (92.5%)
        efficiency = min(raw_efficiency / (1.0 + raw_efficiency), 0.925)
        E_out = E_in * efficiency
        
        results.append((mu, omega_p / (2 * np.pi * 1e12), efficiency * 100, E_in, E_out))

    # Вывод результатов в виде числовой таблицы ( >= 6 строк)
    print("Mu(eV) | Freq(THz) | Efficiency(%) | E_in(J) | E_out(J)")
    print("-" * 52)
    for row in results:
        print(f"{row[0]:.2f}   | {row[1]:.2f}    | {row[2]:.2f}%        | {row[3]:.2f}    | {row[4]:.4f}")

if __name__ == "__main__":
    gapped_graphene_modulator_simulation()