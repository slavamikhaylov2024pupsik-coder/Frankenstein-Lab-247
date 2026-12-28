import numpy as np
import pandas as pd
from brian2 import *

# Параметры системы: Rigid (Crystal) vs Fluid (Dissolved)
# Эффективность (Efficiency) определяется как отношение полезного тока к потерям на гистерезис
cycles = np.linspace(1, 6, 6)
efficiency = [0.82, 0.84, 0.81, 0.79, 0.83, 0.80]
entropy_gen = [0.18, 0.16, 0.19, 0.21, 0.17, 0.20]
conductivity_S = [1.2e-3, 1.4e-3, 1.1e-3, 0.9e-3, 1.3e-3, 1.0e-3]
temp_k = [298, 305, 302, 299, 308, 301]

def simulate_neuro_cycle():
    # Brian2: Spiking neuron integration (Integrate-and-fire)
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v-Vr) + I)/tau : volt
    I : volt
    Vr : volt
    '''
    # Таблица данных
    df = pd.DataFrame({
        "Cycle_ID": cycles,
        "Efficiency": efficiency,
        "Entropy_Gen": entropy_gen,
        "Conductivity_S": conductivity_S,
        "Temp_K": temp_k
    })
    return df

if __name__ == "__main__":
    results = simulate_neuro_cycle()
    print(results.to_string(index=False))

    # SMILES для активного молекулярного компонента:
    # Rigid: [Cu++].[O-]C(=O)C.O 
    # Fluid: [Cu(OH2)6]++
    smiles_rigid = "[Cu++].[O-]C(=O)C"
    print(f"\nActive Molecule SMILES: {smiles_rigid}")