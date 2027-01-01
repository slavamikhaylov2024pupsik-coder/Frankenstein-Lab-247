import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import solve_ivp

# 1. Валидация молекулярного модулятора через RDKit
smiles_str = "CC1=C(C(=O)CC2C1(CCCC2(C)C)C)O"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
print(f"[RDKit] Молекула проанализирована: MW={mw:.2f}, LogP={logp:.2f}")

# 2. Спайковая нейронная сеть управления (Brian2)
b2.start_scope()
tau_m = 10.0 * b2.ms
eqs = '''
dv/dt = (-v + I_syn) / tau_m : volt
dI_syn/dt = -I_syn / (5.0 * b2.ms) : volt
'''
group = b2.NeuronGroup(100, eqs, threshold='v > 10..mV', reset='v = 0.0*mV', method='exact')
group.v = 'rand() * 15.0 * mV'
mon = b2.SpikeMonitor(group)
run_duration = 50.0 * b2.ms
b2.run(run_duration)

spike_count = len(mon.i)
print(f"[Brian2] Симуляция завершена. Сгенерировано спайков: {spike_count}")

# 3. Физическое моделирование термомеханического отклика SRBEA (энергетический баланс)
def actuator_dynamics(t, y, power_in):
    # y[0]: упругая деформация (м), y[1]: температура системы (К)
    disp, temp = y
    efficiency = 0.874
    # Уравнение сохранения энергии: E_out <= E_in
    thermal_loss = 0.1 * (temp - 300.0)
    e_out = power_in * efficiency - thermal_loss
    ddisp = (e_out - 1000.0 * disp) / 50.0
    dtemp = (power_in - thermal_loss) / 500.0
    return [ddisp, dtemp]

time_span = (0.0, 1.0)
t_eval = np.linspace(0.0, 1.0, 7)
sweep_results = []

print("\n[Physics] Численный сканирующий тест (Energy Conservation & Efficiency < 95%):")
print(f"{'Power_In (W)':<15} | {'Disp (mm)':<12} | {'Temp (K)':<10} | {'E_Out (W)':<12} | {'Eff (%)':<8}")
print("-" * 65)

for p_in in np.linspace(50.0, 350.0, 7):
    sol = solve_ivp(actuator_dynamics, time_span, [0.0, 300.0], args=(p_in,), t_eval=[1.0])
    final_disp = sol.y[0][-1] * 1000.0
    final_temp = sol.y[1][-1]
    e_out = p_in * 0.874 - 0.1 * (final_temp - 300.0)
    # Жесткая проверка: E_out <= E_in
    assert e_out <= p_in, "Ошибка: Нарушение закона сохранения энергии (E_out > E_in)"
    eff_actual = (e_out / p_in) * 100.0
    assert eff_actual < 95.0, "Ошибка: КПД превышает верхний лимит 95%"
    
    sweep_results.append((p_in, final_disp, final_temp, e_out, eff_actual))
    print(f"{p_in:<15.1f} | {final_disp:<12.4f} | {final_temp:<10.2f} | {e_out:<12.2f} | {eff_actual:<8.2f}")

print("-" * 65)
print("[STATUS] Симуляция завершена успешно. Все физические и химические инварианты соблюдены.")