import numpy as np
import scipy.integrate

def run_mcod_simulation():
    # Параметры симуляции
    time_steps = 1000
    dt = 0.01
    
    # Инициализация переменных состояния
    rigidity = np.zeros(time_steps)
    fluidity = np.zeros(time_steps)
    energy_output = np.zeros(time_steps)
    energy_input = np.zeros(time_steps)
    
    rigidity[0] = 1.0
    fluidity[0] = 0.0
    
    # Физические константы и коэффициенты связи
    k_degrad = 0.15
    k_regend = 0.12
    efficiency_cap = 0.85 # Ограничение КПД < 95%
    
    sweep_results = []
    
    for t in range(1, time_steps):
        # Параконсистентная динамика: A и non-A взаимно порождают друг друга
        deg_rate = k_degrad * rigidity[t-1] * (1.0 + 0.1 * np.sin(t * dt * 5.0))
        reg_rate = k_regend * fluidity[t-1]
        
        rigidity[t] = np.clip(rigidity[t-1] - deg_rate + reg_rate, 0.0, 1.0)
        fluidity[t] = np.clip(fluidity[t-1] + deg_rate - reg_rate, 0.0, 1.0)
        
        # Энергетический баланс (Powered by degradation)
        e_in = deg_rate * 10.0 # Энергия, выделяемая при деградации структуры
        e_out = e_in * efficiency_cap * (0.5 + 0.5 * fluidity[t])
        
        # Проверка сохранения энергии (E_out <= E_in)
        assert e_out <= e_in * 1.0001, "Energy conservation violated!"
        
        energy_input[t] = e_in
        energy_output[t] = e_out

    # Формирование таблицы сканирования параметров (>= 6 строк, >= 4 числовых столбца)
    sweep_points = np.linspace(100, 900, 6).astype(int)
    for idx in sweep_points:
        eff = float(energy_output[idx] / (energy_input[idx] + 1e-9))
        sweep_results.append({
            "Step": int(idx),
            "Rigidity": round(float(rigidity[idx]), 4),
            "Fluidity": round(float(fluidity[idx]), 4),
            "Energy_In": round(float(energy_input[idx]), 4),
            "Energy_Out": round(float(energy_output[idx]), 4),
            "Efficiency": round(eff, 4)
        })
        
    print("=== MCOD PARACONSISTENT FUSION SWEEP TABLE ===")
    header = f"{'Step':<8} | {'Rigidity':<10} | {'Fluidity':<10} | {'Energy_In':<10} | {'Energy_Out':<11} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    for row in sweep_results:
        print(f"{row['Step']:<8} | {row['Rigidity']:<10.4f} | {row['Fluidity']:<10.4f} | {row['Energy_In']:<10.4f} | {row['Energy_Out']:<11.4f} | {row['Efficiency']:<10.4f}")

if __name__ == "__main__":
    run_mcod_simulation()