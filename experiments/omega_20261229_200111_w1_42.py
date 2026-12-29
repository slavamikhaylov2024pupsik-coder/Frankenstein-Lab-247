import numpy as np
import pandas as pd

def simulate_metastable_system(steps=10):
    """
    Симуляция цикла: Rigid (Order) <-> Fluid (Entropy/Degradation).
    Условие: E_out = E_in * (1 - entropy_loss), эффективность < 0.95.
    """
    data = []
    e_in = 100.0
    k_degrad = 0.08  # Коэффициент деградации
    k_regen = 0.075   # Коэффициент регенерации (E_out < E_in)
    
    order_param = 1.0 # Параметр жесткости
    
    for i in range(steps):
        # Деградация структуры снижает жесткость
        order_param -= k_degrad * order_param
        # Регенерация через энергетический приток
        energy_used = e_in * 0.9
        order_param += k_regen * (energy_used / e_in)
        
        e_out = energy_used * 0.94 # Эффективность < 95%
        
        data.append({
            "Step": i + 1,
            "E_In": e_in,
            "E_Out": round(e_out, 3),
            "Rigidity": round(order_param, 4),
            "Efficiency": round(e_out / e_in, 4),
            "Status": "Stable" if 0.5 < order_param < 1.5 else "Critical"
        })
        
    return pd.DataFrame(data)

# Генерация таблицы
df_results = simulate_metastable_system(6)
print(df_results.to_string(index=False))

# SMILES для фоточувствительного полимера (архитектура нейроморфного узла)
# C1=CC=C(C=C1)C=CC=CC2=CC=CC=C2 (Стильбен-производное для фотонной перестройки)
smiles_design = "C1=CC=C(C=C1)C=CC=CC2=CC=CC=C2"
print(f"\nTarget Molecule SMILES: {smiles_design}")