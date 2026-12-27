import numpy as np
from scipy.integrate import odeint

def simulate_nmas_interface():
    """
    Simulation of Neuro-Microplastic Auditing System (N-MAS).
    Modulates spiking frequency based on heavy metal adsorption (D1) 
    and auditing logic (D2).
    """
    # Параметры системы
    time = np.linspace(0, 100, 1000)  # ms
    v_rest = -70.0  # mV
    v_threshold = -50.0  # mV
    tau_m = 10.0  # ms
    
    # Концентрации "контрабандных" ионов (ppm) из фрагмента D3
    ion_concentrations = [0.1, 1.0, 5.0, 10.0, 20.0, 50.0]
    
    results = []
    
    for c in ion_concentrations:
        # Сопротивление R падает при росте концентрации ионов на состаренном пластике (D1)
        resistance = 100.0 / (1.0 + 0.5 * np.log1p(c)) 
        v = v_rest
        spikes = 0
        current = 2.5 # Входной био-сигнал
        
        for t in time:
            dv = (-(v - v_rest) + resistance * current) / tau_m
            v += dv * (time[1] - time[0])
            
            if v >= v_threshold:
                v = v_rest
                spikes += 1
        
        # Эффективность аудита (D2 logic)
        audit_accuracy = 100 * (1 - np.exp(-c/10))
        # Энергопотребление (pJ)
        energy = spikes * 0.85
        # Энтропия интерфейса
        entropy = np.log(1 + c * 0.15)
        
        results.append([c, round(resistance, 2), spikes, round(audit_accuracy, 2), round(energy, 2), round(entropy, 4)])

    # Вывод таблицы
    print(f"{'Ion Conc (ppm)':<15} | {'Resistance (MOhm)':<18} | {'Spikes (Hz)':<12} | {'Audit Acc (%)':<15} | {'Energy (pJ)':<12} | {'S (Entropy)':<10}")
    print("-" * 95)
    for row in results:
        print(f"{row[0]:<15} | {row[1]:<18} | {row[2]:<12} | {row[3]:<15} | {row[4]:<12} | {row[5]:<10}")

if __name__ == "__main__":
    simulate_nmas_interface()

# Molecular description (SMILES for aged polystyrene fragment):
# C1=CC=C(C=C1)C(CC(C1=CC=C(C=C1)C(=O)O)C)C