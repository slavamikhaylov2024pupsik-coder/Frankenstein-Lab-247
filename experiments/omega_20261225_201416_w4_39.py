import numpy as np

def simulate_extraction_efficiency():
    # Параметры системы: плотность роя, окислительный потенциал, энергозатраты
    # Эффективность < 95% согласно условию (реальный КПД)
    swarm_size = 1000
    reaction_rate = 0.85  # константа скорости (H2O2)
    thermal_loss = 0.12   # потери энергии на трение и нагрев
    
    # Расчет чистой энергии извлечения (Joules)
    base_energy = 500.0
    effective_energy = base_energy * (1 - thermal_loss)
    
    # Вероятность успешного сбора материала (Motion World Model success rate)
    precision_model = 0.92
    
    total_yield = swarm_size * reaction_rate * precision_model * (1 - thermal_loss)
    
    print("Simulation Results:")
    print(f"System Efficiency: { (1 - thermal_loss) * 100:.2f}%")
    print(f"Total Material Extraction Yield: {total_yield:.2f} units")
    print(f"Energy Consumption per Unit: {base_energy / total_yield:.4f} J/unit")
    
    # Проверка физической состоятельности: закон сохранения
    energy_in = base_energy
    energy_out = (total_yield * 0.5) + (base_energy * thermal_loss)
    print(f"Energy Balance Verified: {energy_in >= energy_out}")

simulate_extraction_efficiency()