import numpy as np

def simulate_shield_response(ir_intensity, humidity):
    # Константы для моделирования фазового перехода и гигроскопичности
    # Эффективность < 0.95 (энергопотери при фазовом переходе)
    thermal_absorption_coeff = 0.82
    magnetic_transition_threshold = 0.45 
    
    # Расчет поглощенной энергии и отклика
    absorbed_energy = ir_intensity * thermal_absorption_coeff
    phase_state = 1.0 if absorbed_energy > magnetic_transition_threshold else 0.0
    
    # Механическая реакция (смыкание) зависит от влажности и фазы
    # Влажность вызывает расширение гидрогеля, магнитная фаза блокирует тепло
    contraction_factor = (humidity * 0.6) + (phase_state * 0.35)
    
    return min(contraction_factor, 0.94)

ir_levels = [0.1, 0.3, 0.6, 0.9]
humidity_level = 0.5

print("Simulation Results: Efficiency (Closure Degree)")
for ir in ir_levels:
    closure = simulate_shield_response(ir, humidity_level)
    print(f"IR Intensity: {ir}, Closure Efficiency: {closure:.4f}")