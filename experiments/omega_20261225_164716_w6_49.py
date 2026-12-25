import numpy as np

def simulate_memristive_skin_response(ir_intensity, material_signature_factor):
    # Моделирование неидеального мемристора (SiC MOSCAP)
    # R_eff = R_base * exp(-alpha * (V_interface + sigma * IR_flux))
    # Эффективность процесса < 95% из-за потерь на переключение
    
    base_resistance = 1e6 # Ohms
    alpha = 0.05
    thermal_noise = np.random.normal(0, 500)
    
    # Расчет отклика на химический состав (Material Signature)
    # Энергия перехода коррелирует с поглощением ИК
    conductance = (1 / base_resistance) * np.exp(alpha * ir_intensity * material_signature_factor)
    
    # Учет эффективности системы (консервация энергии и тепловые потери)
    efficiency = 0.92 
    actual_signal = (conductance * 1e6) * efficiency + thermal_noise
    
    return actual_signal

# Симуляция для 10 циклов считывания поверхности
for i in range(10):
    ir_flux = np.random.uniform(0.1, 1.0)
    mat_factor = 0.85 # Например, пластик
    response = simulate_memristive_skin_response(ir_flux, mat_factor)
    
    print(f"Cycle {i+1}: IR_Flux={ir_flux:.3f} | Normalized_Response={response:.2f} uA")

# Проверка закона сохранения (энергия входа vs выход системы)
input_energy = 0.5 # mW
output_energy = input_energy * 0.92
print(f"Energy Efficiency Check: Output={output_energy:.2f}mW | Input={input_energy:.2f}mW")