import numpy as np
import scipy.integrate as integrate

# Параметры симуляции физико-химической и нейронной динамики
# Моделирование эффективности деградации и энергетического баланса
def bma_physics_simulation():
    # Входные параметры: ток мышцы (мА), площадь поверхности (см^2), время (с)
    current_input = np.linspace(10.0, 60.0, 6) # 6 точек для таблицы
    surface_area = 25.0 # см^2
    efficiency = 0.84 # КПД < 0.95
    
    results = []
    
    print("--- BMA SYSTEM SWEEP TABLE ---")
    print(f"{'Input_Current(mA)':<20} {'Effective_Power(mW)':<22} {'Degradation_Rate(mg/h)':<24} {'Temp(K)':<10}")
    
    for i_in in current_input:
        # Расчет энергетики с учетом КПД (E_out <= E_in)
        power_in = i_in * 3.3 # Напряжение 3.3В
        power_out = power_in * efficiency
        
        # Кинетика деградации поллютантов на реактивной поверхности
        deg_rate = 1.2 * surface_area * (power_out / 100.0) * 0.91
        
        # Тепловое рассеяние (Закон сохранения энергии)
        dissipated_heat = power_in - power_out
        temp_k = 298.15 + (dissipated_heat * 0.05)
        
        results.append((i_in, power_out, deg_rate, temp_k))
        print(f"{i_in:<20.2f} {power_out:<22.2f} {deg_rate:<24.2f} {temp_k:<10.2f}")

    return results

if __name__ == "__main__":
    bma_physics_simulation()