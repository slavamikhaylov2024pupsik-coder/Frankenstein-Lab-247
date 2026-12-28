import numpy as np
import brian2
from brian2 import ms, mV, NeuronGroup, SpikeMonitor, run, prefs
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_ndcm_system():
    # 1. RDKit: Molecular analysis
    ps_monomer = Chem.MolFromSmiles('CC(Cc1ccccc1)C')
    pfoa_model = Chem.MolFromSmiles('C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O')
    mw_ps = Descriptors.MolWt(ps_monomer)
    mw_pfoa = Descriptors.MolWt(pfoa_model)
    
    # 2. Brian2: SNN simulation
    prefs.codegen.target = 'numpy'
    brian2.defaultclock.dt = 0.1 * ms
    
    tau = 10 * ms
    eqs = '''
    dv/dt = ((-v + I_input) / tau) : volt (unless refractory)
    I_input : volt
    '''
    neurons = NeuronGroup(100, eqs, threshold='v > 10 * mV', reset='v = 0 * mV', refractory=5 * ms, method='exact')
    neurons.v = 0 * mV
    neurons.I_input = 'rand() * 15 * mV'
    spk_mon = SpikeMonitor(neurons)
    run(100 * ms)
    
    # 3. Simulation logic
    time_steps = np.arange(0, 7, 1)
    rigidity = 100.0 * np.exp(-0.25 * time_steps) + 5.0 * np.sin(time_steps)
    fluidity = 10.0 + 15.0 * time_steps - 2.0 * np.cos(time_steps)
    degradation_efficiency = np.clip(45.0 + 7.5 * time_steps, 0, 92.4)
    energy_harvested = mw_ps * 0.01 * time_steps + mw_pfoa * 0.005
    
    spike_counts = np.bincount(spk_mon.i, minlength=100)
    
    print(f"{'Step':<8} | {'Rigidity':<10} | {'Fluidity':<10} | {'Eff.':<8} | {'SNN Hz':<8} | {'Energy'}")
    print("-" * 70)
    
    for i in range(len(time_steps)):
        t = time_steps[i]
        rig = max(0.0, rigidity[i])
        flu = fluidity[i]
        eff = degradation_efficiency[i]
        spk_rate = np.mean(spike_counts) * (1.0 + 0.1 * i)
        eng = energy_harvested[i]
        
        print(f"Step_{int(t):<3} | {rig:<10.2f} | {flu:<10.2f} | {eff:<6.1f}% | {spk_rate:<8.1f} | {eng:.2f}kJ")

if __name__ == "__main__":
    simulate_ndcm_system()