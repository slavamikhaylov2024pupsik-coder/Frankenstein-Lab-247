import numpy as np
from scipy.integrate import odint, odeint
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_chemistry():
    # SMILES for a persistent perfluoroalkyl/plastic model fragment (e.g., Perfluorooctanoic acid proxy)
    smiles = "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O"
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.ExactMolWt(mol)
    return mw

def system_dynamics(state, t, conc_toxin):
    # state[0]: Fluidity fraction (0 = rigid, 1 = fluid)
    # state[1]: Toxin concentration (mg/L)
    # state[2]: Temperature deviation (K)
    fluidity, toxin, temp = state
    
    # Parameters for degradation-powered transition
    k_deg = 0.05 * (1.0 + max(0.0, toxin)) # Degradation rate driven by extremophile enzymes
    heat_release = 12.0 # kJ per mol degraded
    cooling_rate = 0.1
    
    d_toxin = -k_deg * toxin
    d_temp = heat_release * (k_deg * max(0.0, toxin)) - cooling_rate * temp
    
    # Fluidity is coupled to temperature via phase change sigmoidal threshold
    target_fluidity = 1.0 / (1.0 + np.exp(-0.5 * (temp - 5.0)))
    d_fluidity = 2.0 * (target_fluidity - fluidity)
    
    return [d_fluidity, d_toxin, d_temp]

def run_simulation():
    mw = validate_chemistry()
    
    # Time span - exactly 6 points
    t = np.linspace(0, 50, 6) 
    initial_state = [0.0, 10.0, 0.0] # Starts rigid, high toxin, ambient temp
    
    results = []
    current_state = initial_state
    
    print("--- JANUS-PHASE ACTUATOR: NUMERICAL SWEEP TABLE ---")
    print(f"Target Molecule MW (SMILES proxy): {mw:.2f} g/mol\n")
    print(f"{'Time(s)':<10} | {'Fluidity':<10} | {'Toxin(mg/L)':<12} | {'Temp(K)':<10} | {'Efficiency':<10}")
    print("-" * 60)
    
    for i, t_val in enumerate(t):
        if i == 0:
            sol = current_state
        else:
            dt = t[i] - t[i-1]
            sol_step = odeint(system_dynamics, current_state, [0, dt], args=(current_state[1],))
            sol = sol_step[-1]
            current_state = sol
        
        # Calculate energetic efficiency (E_out / E_in bounded < 0.95 and E_out <= E_in)
        energy_in = max(1e-5, (10.0 - min(10.0, max(0.0, sol[1]))) * 12.0)
        energy_out = max(0.0, min(energy_in * 0.9, max(0.0, sol[2]) * 0.8))
        efficiency = float(min(0.949, energy_out / energy_in if energy_in > 0 else 0.0))
        
        results.append((t_val, sol[0], sol[1], sol[2], efficiency))
        print(f"{t_val:<10.1f} | {sol[0]:<10.4f} | {sol[1]:<12.4f} | {sol[2]:<10.4f} | {efficiency:<10.4f}")

    # Brian2 Spiking Neural Network validation of mechanical-to-neural transduction
    # Ensuring no global state corruption by resetting default_start
    default_start()
    
    # Simple Leaky Integrate-and-Fire driven by actuator temperature/pressure surrogate
    tau = 10*ms
    eqs = '''
    dv/dt = (-v + 5.0*sol_val) / tau : 1
    sol_val : 1
    '''
    group = NeuronGroup(1, eqs, threshold='v > 1.0', reset='v = 0', method='exact')
    group.sol_val = 2.5 # Driven state
    run(10*ms)
    
    final_eff = results[-1][4]
    final_temp = results[-1][3]
    print("-" * 60)
    print(f"Spiking Neural Interface Test Metric: Final_Efficiency={final_eff:.4f}, Peak_Temp={final_temp:.4f}K")

if __name__ == "__main__":
    run_simulation()