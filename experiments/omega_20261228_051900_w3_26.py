import numpy as np
from scipy.integrate import odeint

def system_dynamics(y, t, alpha, beta, gamma):
    """
    Модель энтропийного привода:
    Plastic_Mass (M), Energy_Storage (E), Signal_Fidelity (S)
    """
    M, E, S = y
    # dM/dt: Масса пластика убывает (деградация)
    # dE/dt: Энергия растет от распада пластика, но тратится на поддержание сигнала
    # dS/dt: Точность сигнала зависит от энергии и жесткости интерфейса
    
    dm_dt = -alpha * M * (1 + 0.1 * np.sin(t))  # Деградация ускоряется трением
    de_dt = beta * abs(dm_dt) - gamma * E       # Генерация энергии из распада
    ds_dt = 0.5 * E / (1 + E) - 0.1 * S         # Асимптотическое стремление к точности
    
    return [dm_dt, de_dt, ds_dt]

# Параметры (efficiency < 95%)
alpha_val = 0.05  # Скорость распада
beta_val = 0.85   # Эффективность конвертации (85%)
gamma_val = 0.2   # Саморазряд
t = np.linspace(0, 50, 100)
y0 = [100.0, 0.0, 0.0]  # Начальная масса 100 единиц

sol = odeint(system_dynamics, y0, t, args=(alpha_val, beta_val, gamma_val))

print(f"{'Time':<10} | {'Mass (M)':<10} | {'Energy (E)':<10} | {'Signal (S)':<10} | {'Rigidity':<10} | {'Efficiency':<10}")
print("-" * 75)

for i in range(0, 100, 15):
    m, e, s = sol[i]
    rigidity = 0.9 * (1 - np.exp(-e)) # Жесткость растет с энергией
    eff = (beta_val * 100) * (m / 100) # Мгновенная эффективность
    print(f"{t[i]:<10.2f} | {m:<10.2f} | {e:<10.2f} | {s:<10.2f} | {rigidity:<10.2f} | {eff:<10.2f}%")

# SMILES для реактивного интерфейса деградации (окисленный полиэтилен)
# SMILES = "C(C)CC(C)C(=O)O.O[Ti](=O)O"