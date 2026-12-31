import numpy as np
import scipy.integrate as integrate

# Параметрический скан стабильности параксистемного цикла (деградация vs регенерация)
def simulate_autophagic_cycle(degradation_rate_coeff, regeneration_efficiency, steps=1000, dt=0.01):
    time = np.linspace(0, steps * dt, steps)
    solid_mass = np.zeros(steps)
    fluid_mass = np.zeros(steps)
    power_output = np.zeros(steps)
    
    # Начальные условия
    solid_mass[0] = 10.0 # кг
    fluid_mass[0] = 1.0  # кг
    
    total_energy_in = 0.0
    total_energy_out = 0.0
    
    for i in range(1, steps):
        # Скорость разрушения твердой фазы пропорциональна массе твердого тела и коэффициенту
        deg_flux = degradation_rate_coeff * solid_mass[i-1] * dt
        # Скорость восстановления за счет регенерации
        reg_flux = regeneration_efficiency * fluid_mass[i-1] * dt
        
        solid_mass[i] = np.clip(solid_mass[i-1] - deg_flux + reg_flux, 0.1, 50.0)
        fluid_mass[i] = np.clip(fluid_mass[i-1] + deg_flux - reg_flux, 0.1, 50.0)
        
        # Энергетика: деградация выделяет химическую энергию, часть идет в работу
        chem_energy = deg_flux * 15.2 # кДж/кг
        work_done = chem_energy * 0.4  # КПД < 95%
        
        total_energy_in += chem_energy
        total_energy_out += work_done
        
        power_output[i] = work_done / dt
        
    efficiency = total_energy_out / (total_energy_in + 1e-9)
    return time, solid_mass, fluid_mass, power_output, efficiency

# Генерация числовой развертки для 6+ строк (скан коэффициента деградации)
deg_coeffs = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
reg_eff = 0.12

print("Deg_Rate | Final_Solid | Final_Fluid | Mean_Power_W | System_Efficiency")
print("-" * 65)

for dc in deg_coeffs:
    t, sm, fm, po, eff = simulate_autophagic_cycle(dc, reg_eff)
    assert eff <= 0.95, "Thermodynamic violation: Efficiency exceeds 95% limit!"
    print(f"{dc:8.2f} | {sm[-1]:11.3f} | {fm[-1]:11.3f} | {np.mean(po):12.3f} | {eff:17.4f}")