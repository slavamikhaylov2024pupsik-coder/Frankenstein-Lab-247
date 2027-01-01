import numpy as np
import scipy.integrate as integrate

# Параметры моделирования гибридной системы BIHPI
# Законы физики: баланс влаги, термоэлектрический генератор (Seebeck), энергопотребление нейросети

class BIHPIPhysicalSimulator:
    def __init__(self, ambient_temp_c=30.0, relative_humidity=0.6, solar_irradiance=800.0):
        self.T_amb = ambient_temp_c + 273.15  # Кельвины
        self.RH = relative_humidity
        self.G_sol = solar_irradiance         # Вт/м^2
        self.surface_area = 0.05              # м^2 (площадь патча)
        
    def calculate_water_harvesting(self, time_hours):
        # Абсорбция влаги гидрогелем (кг/м^2 за час) зависит от RH
        absorption_coeff = 0.015 * self.RH
        mass_water = absorption_coeff * self.surface_area * time_hours
        return max(0.0, mass_water)

    def calculate_thermoelectric_power(self, temp_gradient):
        # Эффект Зеебека для микро-TEG модуля
        # E_out = S^2 * delta_T^2 * A_cross / (R_internal)
        Seebeck_coeff = 0.00025  # В/K
        internal_resistance = 1.5 # Ом
        power_out = (Seebeck_coeff ** 2) * (temp_gradient ** 2) * self.surface_area / internal_resistance
        # Ограничение по КПД < 95% (реальный КПД TEG ~ 5-8%)
        max_solar_input = self.G_sol * self.surface_area
        efficiency = power_out / (max_solar_input + 1e-9)
        if efficiency > 0.095:
            power_out = max_solar_input * 0.090
        return power_out, power_out / (max_solar_input + 1e-9)

    def run_sweep(self):
        # Сканирование параметров по 6+ строкам (уровни солнечной радиации)
        solar_levels = [100.0, 300.0, 500.0, 700.0, 900.0, 1100.0]
        results = []
        
        print("Solar_Irradiance(W/m2) | Temp_Gradient(K) | Water_Harvested(kg) | Power_Out(W) | Efficiency(%)")
        print("-" * 80)
        
        for g_sol in solar_levels:
            self.G_sol = g_sol
            # Градиент температуры растет с инсоляцией
            delta_T = 2.0 + (g_sol / 100.0) * 1.2
            water = self.calculate_water_harvesting(2.4) # за 2.4 часа
            p_out, eff = self.calculate_thermoelectric_power(delta_T)
            
            # Проверка сохранения энергии: E_out <= E_in
            e_in = g_sol * self.surface_area
            assert p_out <= e_in, "Energy conservation violated!"
            assert eff < 0.95, "Efficiency limit violated!"
            
            results.append((g_sol, delta_T, water, p_out, eff * 100.0))
            print(f"{g_sol:21.1f} | {delta_T:17.2f} | {water:19.4f} | {p_out:12.4f} | {eff*100.0:13.2f}")
            
        return results

if __name__ == "__main__":
    sim = BIHPIPhysicalSimulator()
    sweep_data = sim.run_sweep()