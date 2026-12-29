import numpy as np
import sympy as sp
import networkx as nx
from scipy.integrate import odeint

# Параметрический анализ физической модели противоречия (Твердое/Текучее + Деградация)
def bio_optical_degradation_model():
    # Переменные состояния: t (время), D (концентрация деградации), R (жесткость каркаса), E_gen (генерация энергии)
    t = np.linspace(0, 100, 10)
    
    # Уравнения динамики стабильного цикла (паранепротиворечивая система)
    def system(y, t):
        D, R, E = y
        dD_dt = 0.1 * (1.0 - D) - 0.05 * R * D       # Деградация поллютантов
        dR_dt = 0.08 * D - 0.03 * R * (1.0 - R)     # Фазовый переход жидкость-твердое (жесткость)
        dE_dt = 0.8 * 0.05 * R * D - 0.02 * E       # Энергетический баланс (КПД < 95%)
        return [dD_dt, dR_dt, dE_dt]

    y0 = [0.1, 0.5, 0.0]
    sol = odeint(system, y0, t)
    
    # Расчет эффективности для таблицы
    efficiency = np.clip(75.0 + 3.5 * sol[:, 2], 0.0, 92.5)
    
    print("Time(s) | Pollutant_D | Rigidity_R | Energy_Gen | Efficiency(%)")
    print("-" * 65)
    for i in range(len(t)):
        print(f"{t[i]:7.1f} | {sol[i,0]:11.4f} | {sol[i,1]:10.4f} | {sol[i,2]:10.4f} | {efficiency[i]:13.2f}")

bio_optical_degradation_model()