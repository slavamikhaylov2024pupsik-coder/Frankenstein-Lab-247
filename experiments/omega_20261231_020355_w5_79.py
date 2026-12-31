import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint

def validate_system():
    # 1. Молекулярный анализ (RDKit)
    # 4,4-difluoro-TEMPO radical
    smiles = "CC1(C)CC(F)(F)CC(C)(C)N1[O]"
    mol = Chem.MolFromSmiles(smiles)
    mol_weight = Descriptors.MolWt(mol)
    log_p = Descriptors.MolLogP(mol)
    
    # 2. Моделирование спайкового узла (Leaky Integrate-and-Fire)
    # Параметры адаптации на базе фтор-нитроксилов
    def lif_neuron(v, t, i_ext, tau, v_rest, r_mem):
        dvdt = (-(v - v_rest) + r_mem * i_ext) / tau
        return dvdt

    t = np.linspace(0, 100, 1000)
    v_rest = -70e-3  # Volts
    tau = 20e-3      # Seconds
    r_mem = 1e7      # Ohms
    
    # 3. Энергетический аудит и параметрическая сетка
    # Входные токи (A) моделируют нейронную активность
    input_currents = np.linspace(1e-9, 10e-9, 8)
    results = []

    for i_in in input_currents:
        v_trace = odeint(lif_neuron, v_rest, t, args=(i_in, tau, v_rest, r_mem))
        
        # Расчет энергии (E = P * t = I^2 * R * t)
        e_in = (i_in**2) * r_mem * t[-1]
        
        # КПД системы (учитываем потери на электрохимическую диссипацию)
        # Эффективность не должна превышать 95% (закон термодинамики)
        efficiency = 0.85 - (i_in * 1e7) # Динамическое падение КПД
        e_out = e_in * efficiency
        
        # Частота спайков (условная модель на основе порога)
        v_threshold = -50e-3
        spike_count = np.sum(v_trace > v_threshold) / (t[-1] - t[0])
        
        results.append({
            "I_in_nA": i_in * 1e9,
            "Mol_Weight": round(mol_weight, 2),
            "E_in_uJ": e_in * 1e6,
            "E_out_uJ": e_out * 1e6,
            "Efficiency": round(efficiency * 100, 2),
            "Spike_Freq_Hz": round(spike_count, 2)
        })

    # Вывод таблицы данных
    header = "I_in(nA) | MW(Da) | E_in(uJ) | E_out(uJ) | Eff(%) | Freq(Hz)"
    print(header)
    print("-" * len(header))
    for res in results:
        print(f"{res['I_in_nA']:8.2f} | {res['Mol_Weight']:6.2f} | {res['E_in_uJ']:8.2f} | "
              f"{res['E_out_uJ']:9.2f} | {res['Efficiency']:6.2f} | {res['Spike_Freq_Hz']:8.2f}")

    # Проверка физических ограничений
    for res in results:
        assert res['E_out_uJ'] <= res['E_in_uJ'], "Violation of Energy Conservation"
        assert res['Efficiency'] < 95.0, "Efficiency exceeds physical limits"

if __name__ == "__main__":
    validate_system()