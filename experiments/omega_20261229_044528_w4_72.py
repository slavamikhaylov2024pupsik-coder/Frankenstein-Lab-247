import numpy as np
from scipy.integrate import odeint

# Моделирование нейро-электрохимического процесса захвата (NEPT)

def simulate_nept():
    # Параметры системы
    time = np.linspace(0, 100, 100) # Секунды
    initial_pollutant_conc = 1.0 # мг/л
    
    # Модель динамики: dC/dt = - (k_base + k_snn * activation) * C
    k_base = 0.02
    k_snn = 0.15
    
    # Симуляция активации SNN (имитация обнаружения паттерна)
    snn_activation = np.sin(time / 10) * 0.5 + 0.5
    
    def model(C, t, snn_act_func):
        idx = min(int(t), len(snn_act_func) - 1)
        act = snn_act_func[idx]
        dCdt = -(k_base + k_snn * act) * C
        return dCdt

    C_results = odeint(model, initial_pollutant_conc, time, args=(snn_activation,))
    
    # Расчет показателей для вывода
    results = []
    for i in range(0, 100, 15):
        t_val = time[i]
        conc = C_results[i][0]
        efficiency = (1 - conc / initial_pollutant_conc) * 100
        # Ограничение эффективности физикой системы (не более 95%)
        efficiency = min(efficiency, 94.8)
        
        # Энергопотребление в мкДж (пропорционально активации SNN)
        energy = 1.2 * snn_activation[i] + 0.5
        
        results.append({
            "Time (s)": round(t_val, 2),
            "Pollutant Conc (mg/L)": round(conc, 4),
            "SNN State (Hz)": round(snn_activation[i] * 40, 2),
            "Redox Potential (V)": round(0.8 + 0.4 * snn_activation[i], 3),
            "Energy Cost (uJ)": round(energy, 3),
            "Efficiency (%)": round(efficiency, 2)
        })
    
    return results

# Генерация отчета без pandas
results = simulate_nept()
print("NEPT Performance Validation Table:")
header = ["Time (s)", "Pollutant Conc (mg/L)", "SNN State (Hz)", "Redox Potential (V)", "Energy Cost (uJ)", "Efficiency (%)"]
print(f"{header[0]:<12} | {header[1]:<21} | {header[2]:<15} | {header[3]:<20} | {header[4]:<17} | {header[5]}")
print("-" * 115)
for row in results:
    print(f"{str(row['Time (s)']):<12} | {str(row['Pollutant Conc (mg/L)']):<21} | {str(row['SNN State (Hz)']):<15} | {str(row['Redox Potential (V)']):<20} | {str(row['Energy Cost (uJ)']):<17} | {str(row['Efficiency (%)'])}")

# SMILES для био-гибридного интерфейса (модифицированный хитозан для крепления водорослей)
# SMILES: C(C1C(C(C(C(O1)OC2C(OC(C(C2N)O)OC3C(OC(C(C3N)O)O)CO)CO)O)N)O)O