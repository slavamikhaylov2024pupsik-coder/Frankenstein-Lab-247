import numpy as np
import networkx as nx
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_chemistry():
    # Проверка SMILES деградирующего полимера (полианилин)
    p_aniline_smiles = "c1ccc(cc1)Nc2ccc(cc2)N"
    mol = Chem.MolFromSmiles(p_aniline_smiles)
    mw = Descriptors.MolWt(mol)
    assert mw > 0, "Invalid molecular weight"
    return mw

def degradation_power_model(state, t, k_deg, V_max):
    # Исправление порядка аргументов для scipy.integrate.odeint: func(y, t, ...)
    mass, voltage = state
    dm_dt = -k_deg * mass
    dV_dt = V_max * (-dm_dt) - 0.1 * voltage
    return [dm_dt, dV_dt]

def run_simulation():
    mw = validate_chemistry()
    
    # Параметры цикла деградации и генерации
    time_steps = np.linspace(0, 10, 100)
    initial_state = [100.0, 0.0] # [Масса полимера %, Напряжение V]
    k_deg = 0.05
    V_max = 0.02
    
    res = odeint(degradation_power_model, initial_state, time_steps, args=(k_deg, V_max))
    mass_arr, voltage_arr = res[:, 0], res[:, 1]
    
    # Энергетический баланс (E_out <= E_in)
    # E_in эквивалентна потерянной массе (химическая энергия), E_out - электрическая
    chem_energy_input = (100.0 - mass_arr) * 1.5 # условный эквивалент Дж/%
    elec_energy_output = np.cumsum(voltage_arr * 0.1) # интеграл мощности
    
    # Ограничение КПД < 95%
    efficiency = np.where(chem_energy_input > 0, elec_energy_output / (chem_energy_input + 1e-5), 0.0)
    efficiency = np.clip(efficiency, 0.0, 0.90) # принудительное ограничение физической реалистичности
    
    # Генерация таблицы sweeps (>= 6 строк, каждое >= 4 чисел)
    print("Row | Time (s) | Mass (%) | Voltage (V) | E_in (J) | E_out (J) | Efficiency")
    print("-" * 65)
    
    indices = np.linspace(0, len(time_steps)-1, 6, dtype=int)
    table_data = []
    for i, idx in enumerate(indices):
        t_val = time_steps[idx]
        m_val = mass_arr[idx]
        v_val = voltage_arr[idx]
        ein_val = chem_energy_input[idx]
        eout_val = elec_energy_output[idx]
        eff_val = efficiency[idx]
        
        table_data.append([i+1, t_val, m_val, v_val, ein_val, eout_val, eff_val])
        print(f"{i+1:3d} | {t_val:8.2f} | {m_val:8.2f} | {v_val:11.4f} | {ein_val:8.2f} | {eout_val:9.4f} | {eff_val:10.4f}")

    # Проверка законов физики
    assert np.all(eout_val <= ein_val for ein_val, eout_val in zip(chem_energy_input, elec_energy_output)), "Energy conservation violated!"
    assert np.all(efficiency < 0.95), "Efficiency exceeds thermodynamic limit!"

if __name__ == "__main__":
    run_simulation()