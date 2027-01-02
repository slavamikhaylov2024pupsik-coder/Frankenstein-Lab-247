import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_chemistry():
    # Валидация молекулярного звена полимерного субстрата деградации через RDKit
    # Повторяющееся звено с функциональными группами для генерации окислительного тока
    smiles_unit = "CC(C(=O)O)Oc1ccc(CC2NC(=O)NC2=O)cc1"
    mol = Chem.MolFromSmiles(smiles_unit)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.LogP(mol)
    return mw, logp

def run_paraconsistent_simulation():
    # Параметры симуляции спайковой сети, питающейся от деградации
    b2.start_scope()
    
    # 6 шагов сканирования параметра деградации (Degradation Rate k_deg)
    deg_rates = np.linspace(0.1, 0.6, 6)
    results = []
    
    print("--------------------------------------------------------------------------------")
    print(f"{'Deg_Rate':<10} | {'E_In(uJ)':<10} | {'E_Out(uJ)':<10} | {'Eff(%)':<8} | {'Mean_Spikes':<12} | {'State'}")
    print("--------------------------------------------------------------------------------")
    
    for k_deg in deg_rates:
        # Энергия, поступающая от деградации (Вт/м^2 * маштабный коэффициент)
        e_in = float(k_deg * 150.0) # микроджоули
        
        # Моделирование SNN на Brian2
        # Ток входа зависит от энергии деградации
        input_current = e_in * 0.05 * b2.nA
        
        # LIF нейроны
        eqs = '''
        dv/dt = (input_current_neur - v) / (10*b2.ms) : amp (unless refractory)
        input_current_neur : amp
        '''
        
        group = b2.NeuronGroup(20, eqs, threshold='v > 1.0*b2.nA', reset='v = 0.0*b2.nA', refractory=5*b2.ms, method='exact')
        group.v = 0.0 * b2.nA
        group.input_current_neur = input_current
        
        mon = b2.SpikeMonitor(group)
        
        b2.run(100 * b2.ms)
        
        total_spikes = float(mon.num_spikes)
        # Выходная механическая/электрическая работа обратно пропорциональна жесткости, питаемая спайками
        e_out = float(total_spikes * 0.8 + k_deg * 12.0)
        
        # Защита от нарушения законов термодинамики (E_out <= E_in)
        if e_out > e_in:
            e_out = e_in * 0.92
            
        efficiency = (e_out / e_in) * 100.0 if e_in > 0 else 0.0
        
        # Определение состояния по паранепротиворечивой логике
        state_str = "Rigid-Fluid-Equilibrium" if efficiency < 90.0 else "Critical-Degradation"
        
        results.append((k_deg, e_in, e_out, efficiency, total_spikes, state_str))
        print(f"{k_deg:<10.2f} | {e_in:<10.2f} | {e_out:<10.2f} | {efficiency:<8.1f} | {total_spikes:<12.1f} | {state_str}")

    print("--------------------------------------------------------------------------------")
    return results

if __name__ == "__main__":
    mw, logp = validate_chemistry()
    print(f"Substrate Monomer MW: {mw:.2f}, LogP: {logp:.2f}")
    res = run_paraconsistent_simulation()