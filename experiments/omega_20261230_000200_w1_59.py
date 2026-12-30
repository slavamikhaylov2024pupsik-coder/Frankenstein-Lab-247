import numpy as np
from scipy.integrate import solve_ivp

def power_gate_simulation():
    # Параметры моделирования силового переключателя на Ga2O3
    # Входные напряжения (В)
    voltages = np.linspace(0.0, 50.0, 7)
    
    # Константы материала и геометрические параметры
    permittivity_ga2o3 = 10.0 * 8.854e-12  # Ф/м
    burgers_vector = 0.35e-9             # м
    base_trap_density = 1e16             # 1/м^3
    
    results = []
    
    for V in voltages:
        # Моделирование локального разогрева и деформации (градиентная пластичность)
        # Энергетический баланс: E_in = V * I, E_out <= 0.95 * E_in
        electric_field = V / 1e-6 # Напряженность поля на барьере Шоттки (В/м)
        
        # Плотность дислокаций по механизму strain gradient
        rho_t = base_trap_density * (1.0 + (electric_field / 1e8)**2)
        
        # Ток утечки с учетом ловушек и рекомбинации
        leakage_current = 1e-9 * np.exp(electric_field / 5e7) * (1.0 + 0.1 * np.log(1.0 + rho_t / 1e16))
        
        # Потребляемая мощность (Вт)
        power_in = V * leakage_current
        
        # Полезная рассеиваемая/утилизируемая энергия с КПД 85% (< 95%)
        efficiency = 0.85
        power_out = power_in * efficiency
        
        results.append((V, electric_field, rho_t, leakage_current, power_in, power_out))
        
    print("V_bias(V) | E_field(V/m)     | Dislocation_Density(1/m^3) | Leakage_Current(A) | P_in(W)    | P_out(W)")
    print("-" * 88)
    for r in results:
        print(f"{r[0]:9.1f} | {r[1]:16.2e} | {r[2]:26.2e} | {r[3]:18.2e} | {r[4]:10.2e} | {r[5]:10.2e}")

if __name__ == "__main__":
    power_gate_simulation()