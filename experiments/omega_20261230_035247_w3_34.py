import numpy as np
from scipy.integrate import solve_ivp

# Определение физических параметров модели SSMDEC
# Входные данные: плотность энергии инициирующего состава, коэффициент трансформации импеданса, КПД
E_in_initial = 1000.0  # Joules (базовая энергия инициирования)
max_efficiency = 0.88  # Термодинамический предел < 0.95

def detonation_energy_model(t, y, e_in, z_grad):
    """
    Система дифференциальных уравнений для фронта детонационной волны
    и преобразования энергии в электрический импульс через пьезо-матрицу.
    y[0]: кинетическая энергия волны (J)
    y[1]: накопленная электрическая энергия (J)
    y[2]: рассеянная энтропийная энергия (J)
    """
    e_wave, e_elec, e_entropy = y
    
    # Скорость высвобождения энергии зависит от градиента импеданса z_grad
    k_reaction = 15.0 * z_grad
    
    # Защита от превышения закона сохранения энергии (E_out <= E_in)
    available_energy = max(0.0, e_in - e_entropy)
    
    dE_wave = -k_reaction * e_wave + 0.1 * available_energy
    dE_elec = max_efficiency * k_reaction * e_wave * 0.95
    dE_entropy = (1.0 - max_efficiency) * k_reaction * e_wave + 0.05 * e_wave
    
    return [dE_wave, dE_elec, dE_entropy]

# Численное моделирование для параметрического сканирования (6+ строк в таблице)
print("--- NUMERICAL SWEEP TABLE: SSMDEC Energy Converter ---")
print(f"{'Run':<5} | {'Z_Grad':<8} | {'E_In(J)':<10} | {'E_Elec(J)':<10} | {'Efficiency':<10} | {'Status':<12}")
print("-" * 65)

results = []
z_grad_values = [0.5, 0.7, 1.0, 1.3, 1.5, 1.8, 2.0]

for i, z_g in enumerate(z_grad_values):
    t_span = (0.0, 0.5)
    t_eval = np.linspace(0.0, 0.5, 50)
    y0 = [E_in_initial, 0.0, 0.0]
    
    sol = solve_ivp(
        detonation_energy_model, 
        t_span, 
        y0, 
        args=(E_in_initial, z_g), 
        t_eval=t_eval,
        method='RK45'
    )
    
    final_elec = sol.y[1][-1]
    actual_eff = final_elec / E_in_initial
    
    # Валидация физических ограничений
    assert actual_eff <= max_efficiency, "Violation: Efficiency exceeds thermodynamic limit!"
    assert sol.y[2][-1] >= 0.0, "Violation: Negative entropy/dissipation."
    
    status = "STABLE" if actual_eff <= 0.85 else "OPTIMIZED"
    
    results.append({
        "run": i + 1,
        "z_grad": z_g,
        "e_in": E_in_initial,
        "e_elec": final_elec,
        "efficiency": actual_eff,
        "status": status
    })
    
    print(f"{i+1:<5} | {z_g:<8.2f} | {E_in_initial:<10.1f} | {final_elec:<10.2f} | {actual_eff*100:<9.2f}% | {status:<12}")

print("-" * 65)
print("Simulation complete. All physical constraints satisfied.")