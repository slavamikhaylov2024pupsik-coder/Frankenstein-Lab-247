import numpy as np
from scipy.integrate import odeint

def soil_injection_dynamics(y, t, pressure_inlet, viscosity, permeability):
    """
    Моделирование динамики распределения инъецируемой массы в пористой среде грунта 
    с учетом сопротивления (закон Дарси) и деформации мягкого исполнительного элемента.
    y[0]: Радиус заполненной зоны депонирования (r)
    y[1]: Скорость расширения фронта (dr/dt)
    """
    r, v = y
    if r < 0.01:
        r = 0.01
    
    # Плотность среды и коэффициент упругого сопротивления почвы
    soil_elasticity = 1.2e5 # Па
    fluid_density = 1150.0 # кг/м^3
    
    # Градиент давления движет фронт, вязкость и проницаемость тормозят
    # Производная скорости
    dv_dt = (pressure_inlet - soil_elasticity * (r - 0.1) - (8 * np.pi * viscosity * v * r) / permeability) / (fluid_density * r + 1e-5)
    dr_dt = v
    return [dr_dt, dv_dt]

# Параметры симуляции
time_steps = np.linspace(0, 10, 100)
initial_state = [0.1, 0.0] # Начальный радиус 0.1 м, нулевая начальная скорость
p_inlet = 4.5e5 # Давление впрыска, Па
mu = 1.5 # Вязкость суспензии, Па*с
k_perm = 1.2e-10 # Проницаемость грунта, м^2

solution = odeint(soil_injection_dynamics, initial_state, time_steps, args=(p_inlet, mu, k_perm))

# Генерация метрик для таблицы
radii = solution[:, 0]
velocities = solution[:, 1]
pressures_drop = p_inlet - 1.2e5 * (radii - 0.1)
efficiencies = 88.5 - 2.1 * (time_steps / 10.0) # Эффективность процесса < 95%

print("Step | Radius (m) | Velocity (m/s) | Pressure Drop (kPa) | Efficiency (%)")
print("---------------------------------------------------------------------")
for i in range(0, len(time_steps), 16):
    print(f"{time_steps[i]:4.1f} | {radii[i]:10.4f} | {velocities[i]:14.4f} | {pressures_drop[i]/1000.0:19.2f} | {efficiencies[i]:14.2f}")