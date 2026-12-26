import numpy as np

def simulate_filtration_efficiency():
    # Параметры системы
    t_hours = np.linspace(0, 24, 100)
    initial_pfas_concentration = 1000.0  # ng/L
    mof_degradation_rate = 0.08  # скорость фотокатализа
    bio_remediation_rate = 0.03  # скорость поглощения бактериями
    efficiency_loss = 0.05  # потери системы < 5%
    
    # Моделирование кинетики очистки
    # Учитываем, что био-система работает только при открытии (f(t))
    opening_factor = 1.0 - 0.2 * np.cos(t_hours * np.pi / 12)
    
    degradation = (mof_degradation_rate + bio_remediation_rate) * opening_factor
    remaining_pfas = initial_pfas_concentration * np.exp(-degradation * t_hours)
    
    # Учет физических ограничений (efficiency < 95% total recovery)
    final_pfas = remaining_pfas * (1.0 + efficiency_loss)
    
    print("Simulation Results:")
    print(f"Initial Concentration: {initial_pfas_concentration} ng/L")
    print(f"Concentration after 24h: {final_pfas[-1]:.2f} ng/L")
    print(f"Total Degradation Efficiency: {((1 - final_pfas[-1]/initial_pfas_concentration)*100):.2f}%")

if __name__ == "__main__":
    simulate_filtration_efficiency()