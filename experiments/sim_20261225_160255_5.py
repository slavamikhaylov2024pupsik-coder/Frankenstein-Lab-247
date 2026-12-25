import numpy as np

def simulate_device_performance():
    # Параметры физической модели: Cu-MOF + SiC-MOSCAP
    # Эффективность преобразования влажности в напряжение (mV/%RH)
    sensitivity = 12.5 
    # Внутреннее сопротивление (Ohm)
    base_resistance = 1.2e6
    # Тестовые данные влажности
    humidity_levels = np.array([10, 30, 50, 70, 90])
    
    # Расчет выходного потенциала (V) с учетом неидеальностей SiC-MOSCAP
    # V_out = (sensitivity * humidity) * efficiency_factor
    efficiency_factor = 0.88 # < 95%
    v_out = (sensitivity * humidity_levels / 1000) * efficiency_factor
    
    # Расчет мощности (W) для записи в мемристор
    power_draw = (v_out**2) / base_resistance
    
    print("Humidity(%), Output_Voltage(V), Power_Draw(W)")
    for i in range(len(humidity_levels)):
        print(f"{humidity_levels[i]:.1f}, {v_out[i]:.4f}, {power_draw[i]:.2e}")

if __name__ == "__main__":
    simulate_device_performance()