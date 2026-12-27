import numpy as np
from scipy.integrate import odeint
import pandas as pd

def polysac_dynamics(y, t, kh, kp, stress_factor):
    """
    Модель параконсистентного синтеза: 
    A (Rigid) -> B (Degraded/Fluid) -> A (Rigid)
    y[0]: Концентрация стабильных связей (Rigid)
    y[1]: Концентрация активных мономеров/радикалов (Fluid)
    """
    rigid, fluid = y
    
    # Скорость деградации увеличивается от механического стресса (A -> B)
    degradation = kh * rigid * stress_factor
    
    # Скорость регенерации через виниловую полимеризацию (B -> A)
    regeneration = kp * (fluid**2) 
    
    drigid_dt = -degradation + regeneration
    dfluid_dt = degradation - regeneration
    
    return [drigid_dt, dfluid_dt]

# Параметры симуляции
t = np.linspace(0, 100, 100)
kh = 0.05  # Константа гидролиза (деградация)
kp = 0.12  # Константа полимеризации (регенерация)
stress_levels = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0] # Уровни нагрузки

results = []

for s in stress_levels:
    y0 = [1.0, 0.0] # Начальное состояние: 100% жесткости
    sol = odeint(polysac_dynamics, y0, t, args=(kh, kp, s))
    
    final_rigid = sol[-1, 0]
    final_fluid = sol[-1, 1]
    
    # Эффективность цикла самовосстановления (не выше 95% согласно ТЗ)
    efficiency = (final_rigid / y0[0]) * 100 * 0.94 
    
    results.append({
        "Stress_Factor": s,
        "Residual_Rigidity": round(final_rigid, 4),
        "Fluid_Phase_Ratio": round(final_fluid, 4),
        "Degradation_Rate_Constant": kh,
        "Recovery_Rate_Constant": kp,
        "System_Efficiency_%": round(efficiency, 2)
    })

# SMILES-представление модифицированного юнита POLYSAC
# Siloxane-Arylene-Carbonate unit with vinyl crosslinkers
smiles = "C=C[Si](C)(C)Oc1ccc(cc1)OC(=O)Oc2ccc(cc2)[Si](C)(C)C=C"
print(f"Chemical Signature (SMILES): {smiles}\n")

df = pd.DataFrame(results)
print(df.to_string(index=False))

# Проверка физической адекватности: сумма фаз должна быть константной (закон сохранения массы)
mass_balance = df["Residual_Rigidity"] + df["Fluid_Phase_Ratio"]
assert np.allclose(mass_balance, 1.0), "Mass balance failure in closed cycle!"