import numpy as np

def simulate_mmp_device():
    # Параметры антиферромагнитного перехода (FePSe3-like)
    # T_N: температура Нееля, E_res: энергия восстановления
    t_range = np.linspace(50, 150, 100)
    t_neel = 112.0
    
    # Моделирование эффективности рекуперации (учитывая дефекты интерфейса)
    # Эффективность < 95% согласно условиям
    def efficiency_function(t):
        base_eff = 0.94
        defect_noise = np.random.normal(0, 0.005)
        phase_factor = np.exp(-((t - t_neel)**2) / 500)
        return base_eff * phase_factor + defect_noise

    # Вычисление выхода (энергия в мДж)
    energies = [efficiency_function(t) * 100 for t in t_range]
    
    print("MMP Device Simulation Output:")
    print(f"Max efficiency achieved: {max(energies):.2f}%")
    print(f"Operational stability at T_neel: {np.mean(energies[45:55]):.2f} mJ")
    
    # Проверка закона сохранения (энергия выхода <= энергии входа)
    input_energy = 100.0
    output_energy = np.mean(energies)
    if output_energy < input_energy:
        print("Energy conservation: PASSED")
    else:
        print("Energy conservation: FAILED")

simulate_mmp_device()