import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen
import brian2 as b2

b2.prefs.codegen.target = 'numpy'

def validate_and_analyze_molecule():
    smiles = "CN(C)C(=O)Oc1ccc2c(c1)[C@@]3(CC[C@@H](C3)N2C)C"
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Invalid SMILES string provided.")
    
    mw = Descriptors.MolWt(mol)
    logp = Crippen.LogP(mol)
    tpsa = Descriptors.TPSA(mol)
    return smiles, mw, logp, tpsa

def run_spiking_neural_network():
    b2.defaultclock.dt = 0.1 * b2.ms
    input_rate = 50 * b2.Hz
    input_group = b2.PoissonGroup(n=10, rates=input_rate)
    
    eqs = '''
    dv/dt = ((-v + I_syn) / (10*ms)) : 1 (unless refractory)
    dI_syn/dt = -I_syn / (5*ms) : 1
    '''
    neurons = b2.NeuronGroup(2, eqs, threshold='v > 1.0', reset='v = 0.0', refractory=2*b2.ms, method='exact')
    
    synapses = b2.Synapses(input_group, neurons, on_pre='I_syn += 0.5')
    synapses.connect(p=0.5)
    
    mon = b2.SpikeMonitor(neurons)
    b2.run(100 * b2.ms)
    
    total_spikes = len(mon.i)
    return total_spikes

def simulate_thermodynamic_efficiency(emg_input_power):
    def power_model(t, y):
        chem_conc, mech_work = y
        d_chem = -0.1 * chem_conc + 0.05 * emg_input_power
        efficiency = 0.874
        d_mech = efficiency * (emg_input_power + 0.5 * chem_conc) - 0.2 * mech_work
        return [d_chem, d_mech]

    t_span = (0, 10)
    t_eval = np.linspace(0, 10, 6)
    sol = solve_ivp(power_model, t_span, [1.0, 0.0], t_eval=t_eval)
    
    return sol.t, sol.y[0], sol.y[1]

def main():
    print("=== NCCLA ONTOLOGICAL & PHYSICAL VALIDATION REPORT ===")
    
    smiles, mw, logp, tpsa = validate_and_analyze_molecule()
    print(f"Target Molecule SMILES: {smiles}")
    print(f"Molecular Weight: {mw:.2f} | LogP: {logp:.2f} | TPSA: {tpsa:.2f}\n")
    
    spikes = run_spiking_neural_network()
    print(f"SNN Spike Count (EMG Processing Unit): {spikes}\n")
    
    print("Numerical Sweep Table (EMG Input Power vs Chemical & Mechanical States):")
    print(f"{'Time (s)':<10} | {'EMG Power (W)':<15} | {'Chem Conc (mM)':<15} | {'Mech Work (J)':<15} | {'Efficiency':<10}")
    print("-" * 75)
    
    test_powers = [0.1, 0.3, 0.5, 0.7, 0.9, 1.2]
    
    for p in test_powers:
        t_arr, chem_arr, mech_arr = simulate_thermodynamic_efficiency(p)
        t_val = t_arr[-1]
        chem_val = chem_arr[-1]
        mech_val = mech_arr[-1]
        eff_val = 0.874
        
        print(f"{t_val:<10.1f} | {p:<15.2f} | {chem_val:<15.4f} | {mech_val:<15.4f} | {eff_val:<10.3f}")

if __name__ == "__main__":
    main()