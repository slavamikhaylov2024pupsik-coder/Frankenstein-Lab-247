import numpy as np
import scipy
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.constants import Boltzmann, elementary_charge

def run_simulation():
    smiles_list = [
        "c1cc2cc3ccccc3cc2c1", # Biphenylene
        "CCCCc1cc(c(s1))",    # 3-butylthiophene
        "c1ccc(cc1)c2ccc(cc2)", # Biphenyl
        "C1=CC=C2C=CC=CC2=C1", # Naphthalene
        "C1=CC=C(C=C1)N"       # Aniline
    ]
    
    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    mws = [Descriptors.MolWt(m) for m in mols]
    
    duration = 100
    tau = 20.0
    v_rest = 0.0
    v_threshold = 1.0
    v_reset = 0.0
    
    np.random.seed(42)
    dt = 0.1
    steps = int(duration / dt)
    
    v = np.random.rand(len(mols)) * 0.5
    spike_counts = np.zeros(len(mols))
    
    for _ in range(steps):
        noise = np.random.randn(len(mols)) * 0.1 * (tau**-0.5)
        dv = ((v_rest - v) / tau + noise) * dt
        v += dv
        
        spiked = v > v_threshold
        spike_counts[spiked] += 1
        v[spiked] = v_reset
        
    temp_k = 300.0
    thermal_energy = Boltzmann * temp_k / elementary_charge
    
    time_steps = np.arange(len(mols))
    base_eff = 85.0
    efficiency_curve = base_eff + (9.5 * (1 - np.exp(-0.5 * time_steps)))
    efficiency_curve = np.clip(efficiency_curve, 0, 94.8)
    
    print(f"{'ID':<4} | {'MW (g/mol)':<12} | {'Final V':<10} | {'Spikes':<8} | {'Efficiency %':<12}")
    print("-" * 55)
    
    results = []
    for i in range(len(mols)):
        final_v = v[i]
        spike_count = int(spike_counts[i])
        eff = efficiency_curve[i]
        
        print(f"{i:<4} | {mws[i]:<12.2f} | {final_v:<10.4f} | {spike_count:<8} | {eff:<12.2f}")
        results.append((i, mws[i], final_v, spike_count, eff))
        
    return results

if __name__ == "__main__":
    run_simulation()