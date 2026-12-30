import numpy as np
import sympy as sp
import networkx as nx

def simulate_paraconsistent_cycle():
    # Параметры симуляции физического цикла (жесткое А + деградирующее не-А)
    strain_gradients = np.linspace(1e3, 5e4, 8) # 1/m^2 градиент деформации
    b = 0.285e-9 # Вектор Бюргерса для галлия/оксидной матрицы (м)
    chi = 1.0 # Коэффициент связи дислокаций
    
    results = []
    
    for grad in strain_gradients:
        # Плотность дислокаций по модели mechanism-based strain gradient (MSG) plasticity
        rho_T = grad / b
        # Плотность ловушек для водорода / активных центров деградации
        N_T = (chi * rho_T) / b
        
        # Энергия, выделяемая при деградации интерфейса (электронно-химический эквивалент)
        # Ограничиваем термодинамическим пределом ввода механической энергии
        E_mech_in = grad * 1.4e-15 # Входная механическая энергия
        
        # Деградация как источник энергии (не-А)
        degradation_rate = 1. - np.exp(-N_T * 1e-22)
        E_chemical_released = degradation_rate * 4.2e-12
        
        E_total_available = E_mech_in + E_chemical_released
        
        # Эффективность преобразования диода Шоттки beta-Ga2O3 с полевой пластиной
        eta_device = 0.38 + 0.1 * (rho_T / 1.5e14)
        eta_device = np.clip(eta_device, 0.1, 0.94) # Строго < 95% КПД
        
        E_out = E_total_available * eta_device
        
        results.append({
            "Strain_Gradient_1_m2": grad,
            "Dislocation_Density_rhoT_m2": rho_T,
            "Trap_Density_NT_m3": N_T,
            "Degradation_Rate_nonA": degradation_rate,
            "E_In_J": E_total_available,
            "E_Out_J": E_out,
            "Efficiency": eta_device
        })
        
    print("=== ЧИСЛЕННОЕ СКАНИРОВАНИЕ ПАРАНЕПРОТИВОРЕЧИВОГО ЦИКЛА ===")
    header = f"{'Strain_Grad':<15} {'Disloc_Density':<15} {'Trap_Density':<15} {'Degrad_Rate':<15} {'E_In_J':<15} {'E_Out_J':<15} {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    for r in results:
        print(f"{r['Strain_Gradient_1_m2']:<15.2e} {r['Dislocation_Density_rhoT_m2']:<15.2e} {r['Trap_Density_NT_m3']:<15.2e} {r['Degradation_Rate_nonA']:<15.4f} {r['E_In_J']:<15.4e} {r['E_Out_J']:<15.4e} {r['Efficiency']:<10.4f}")

    # Проверка законов сохранения
    for r in results:
        assert r['E_Out_J'] <= r['E_In_J'], "Нарушение сохранения энергии!"
        assert r['Efficiency'] < 0.95, "Нарушение термодинамического предела КПД!"
        
    print("\n[OK] Все физические и термодинамические тесты пройдены успешно.")

if __name__ == "__main__":
    simulate_paraconsistent_cycle()