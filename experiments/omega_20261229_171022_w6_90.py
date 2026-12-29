import numpy as np
from scipy.integrate import odeint

def simulate_entropy_engine():
    # Константы (физические параметры REBCO и Ga2O3)
    IC_0 = 150.0  # Критический ток (A)
    F_RESONANCE = 50.0  # Базовая частота (Hz)
    MU_0 = 4 * np.pi * 1e-7
    THERMAL_CONDUCTIVITY_CELLULOSE = 0.12  # W/(m*K)
    ENERGY_CONSERVATION_LIMIT = 0.95

    # Параметры свипа (частота AC поля в Гц)
    frequencies = np.linspace(10, 200, 8)
    results = []

    for f in frequencies:
        # Моделирование динамического сопротивления (D1: REBCO loss)
        # R_dyn пропорционально частоте и амплитуде поля
        b_applied = 0.5 * np.sin(2 * np.pi * f * 0.01) # Тестовое поле
        r_dyn = 1e-6 * f * (np.abs(b_applied) / 0.1) 
        
        # Ток в катушке
        i_dc = 100.0 # DC carrying current
        
        # Мощность потерь (деградация)
        p_loss = (i_dc**2) * r_dyn
        
        # Энергия, поглощенная органическим слоем (D2/D3)
        # Эффективность захвата тепла для регенерации (модель купола)
        eta_regen = 0.45 * (1 + np.tanh(f / 100))
        p_recovered = p_loss * eta_regen
        
        # Проверка сохранения энергии
        if p_recovered > p_loss * ENERGY_CONSERVATION_LIMIT:
            p_recovered = p_loss * ENERGY_CONSERVATION_LIMIT
            
        efficiency = (p_recovered / (p_loss + 1e-9)) * 100
        
        # Структурная стабильность (условный индекс на основе D2)
        stability_index = np.sqrt(p_recovered) / (1 + 0.01 * f)

        results.append({
            "Freq_Hz": round(f, 2),
            "P_Loss_W": round(p_loss, 4),
            "P_Recov_W": round(p_recovered, 4),
            "Eff_Perc": round(efficiency, 2),
            "Stab_Idx": round(stability_index, 4),
            "R_dyn_uOhm": round(r_dyn * 1e6, 4)
        })

    # Вывод таблицы результатов
    header = f"{'Freq(Hz)':<10} | {'Loss(W)':<10} | {'Recov(W)':<10} | {'Eff(%)':<10} | {'Stability':<10} | {'R_dyn(uOhm)':<10}"
    print(header)
    print("-" * len(header))
    for res in results:
        print(f"{res['Freq_Hz']:<10} | {res['P_Loss_W']:<10} | {res['P_Recov_W']:<10} | {res['Eff_Perc']:<10} | {res['Stab_Idx']:<10} | {res['R_dyn_uOhm']:<10}")

    # SMILES подтверждение (Целлюлозный мономер для регенерации)
    cellulose_smiles = "C(C1C(C(C(C(O1)O)O)O)O)O"
    print(f"\nМолекулярная основа регенерации (SMILES): {cellulose_smiles}")

if __name__ == "__main__":
    simulate_entropy_engine()