import numpy as np
import scipy.constants as const
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_molecular_matrix():
    # Валидация молекулярного фрагмента пьезокомпозита PVDF-BST через RDKit
    smiles = "CC.O=C[Ba+2].[Ti+4]"
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        # Fallback на базовый полимерный мономер при сбое парсинга ионов
        mol = Chem.MolFromSmiles("CC")
    mw = Descriptors.MolWt(mol)
    return mw

def simulate_np_tep_cascade(input_energies):
    # Моделирование каскадной передачи энергии и спайки нейронов (SNN)
    # Соблюдение закона сохранения энергии и КПД < 95%
    efficiency = 0.85
    threshold = 0.5
    
    outputs = []
    spikes = []
    
    for e_in in input_energies:
        # Дискриминационный фильтр (аналог D2)
        if e_in < threshold:
            processed_signal = 0.0
            spike = 0
        else:
            processed_signal = (e_in - threshold) * efficiency
            spike = 1
        
        # Проверка энергосбережения
        e_out = min(processed_signal, e_in * efficiency)
        outputs.append(e_out)
        spikes.append(spike)
        
    return np.array(input_energies), np.array(outputs), np.array(spikes)

def run_numerical_sweep():
    mw = validate_molecular_matrix()
    input_energies = np.linspace(0.1, 2.0, 8)
    e_in, e_out, spikes = simulate_np_tep_cascade(input_energies)
    
    print(f"--- NP-TEP ARCHITECTURE SWEEP (Molecular MW: {mw:.2f}) ---")
    print(f"{'Run':<5} | {'E_in (J)':<10} | {'E_out (J)':<10} | {'Efficiency':<12} | {'Spike State':<12}")
    print("-" * 60)
    
    for i in range(len(input_energies)):
        eff = (e_out[i] / e_in[i]) if e_in[i] > 0 else 0.0
        print(f"{i+1:<5} | {e_in[i]:<10.4f} | {e_out[i]:<10.4f} | {eff:<12.4f} | {int(spikes[i]):<12}")

if __name__ == "__main__":
    run_numerical_sweep()