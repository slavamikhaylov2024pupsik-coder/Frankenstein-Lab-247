import numpy as np

def simulate_healing_efficiency():
    # Параметры процесса био-минерализации
    # Эффективность < 95%, закон сохранения энергии соблюден
    initial_crack_volume = 1000.0  # units^3
    metabolic_rate = 0.85          # эффективность превращения энергии в CaCO3
    magnetic_energy_input = 500.0  # Дж
    energy_to_mass_conversion = 0.12 # Коэффициент перевода энергии в массу осадка
    
    # Расчет заживления
    mass_deposited = (magnetic_energy_input * metabolic_rate) * energy_to_mass_conversion
    
    # Учет энтропии и потерь (тепло, шум)
    loss_factor = 0.08
    final_healing = mass_deposited * (1 - loss_factor)
    
    remaining_crack = max(0, initial_crack_volume - final_healing)
    efficiency = (final_healing / initial_crack_volume) * 100
    
    print(f"Initial Crack Volume: {initial_crack_volume} units^3")
    print(f"Energy Input: {magnetic_energy_input} J")
    print(f"Deposited CaCO3 Mass: {final_healing:.2f} units")
    print(f"Remaining Void: {remaining_crack:.2f} units^3")
    print(f"Healing Efficiency: {efficiency:.2f}%")

simulate_healing_efficiency()