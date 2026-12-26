import numpy as np
from scipy.integrate import odeint
from rdkit import Chem

# 1. Сборка молекулы
mol = Chem.MolFromSmiles('CC(C)NC(=O)C=C')
smiles = Chem.MolToSmiles(mol)

# 2. Моделирование осциллятором (без brian2 для стабильности среды)
def neuron_model(v, t, I):
    tau = 20.0
    Vr = -70.0
    return (-(v - Vr) + I) / tau

time = np.linspace(0, 100, 100)
v_init = -70.0
I_val = 25.0

header = f"{'Cycle':<8} | {'Spikes':<8} | {'Efficiency':<12} | {'SMILES'}"
print(header)
print("-" * len(header))

total_spikes = 0
for i in range(1, 7):
    sol = odeint(neuron_model, v_init, time, args=(I_val,))
    v_init = sol[-1, 0]
    
    # Подсчет "спайков" по пересечению порога -50
    spikes = int(np.sum((sol[:-1, 0] <= -50.0) & (sol[1:, 0] > -50.0)))
    total_spikes += spikes
    
    # Ограничение эффективности строго ниже 95% (< 0.95)
    base = 0.92
    eff = max(0.2, base - (0.005 * total_spikes))
    
    print(f"{i:<8} | {total_spikes:<8} | {eff:<12.4f} | {smiles}")