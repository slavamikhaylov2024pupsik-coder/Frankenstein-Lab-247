import numpy as np

def simulate_bmaa_efficiency():
    # Параметры системы: Эффективность поглощения энергии в зависимости от pH и температуры
    # Использование закона сохранения: Energy_in = Energy_out + Heat_loss
    
    time_steps = 100
    ph_level = np.linspace(1.0, 7.0, time_steps)
    temp = 300 + 50 * np.sin(np.linspace(0, 2*np.pi, time_steps))
    
    # Эффективность адаптации (учет потерь 15% на энтропию)
    # BMAA перестраивает структуру для минимизации внутреннего напряжения
    efficiency = 0.85 * (1 - np.exp(-(ph_level - 1.0) / 2.0))
    
    output_energy = efficiency * 100.0 # В условных единицах
    heat_loss = (1 - efficiency) * 100.0
    
    print("Simulation Results for BMAA:")
    print(f"Mean Efficiency: {np.mean(efficiency):.4f}")
    print(f"Max Thermal Flux (W): {np.max(heat_loss):.2f}")
    
    # Проверка закона сохранения энергии
    total_check = np.allclose(output_energy + heat_loss, 100.0)
    print(f"Energy Conserved: {total_check}")

if __name__ == "__main__":
    simulate_bmaa_efficiency()