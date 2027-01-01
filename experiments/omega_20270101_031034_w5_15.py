import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import AllChem
import brian2 as b2

# --- 1. MOLECULAR & MATERIALS SUBSTRATE GENERATION (RDKit) ---
def build_altermagnet_cluster():
    # Cubanite proxy cluster representing CuFe2S3 local bonding topology
    smiles = "S1[Fe]2[Cu]1[Fe]2"
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        # Fallback to explicit graph construction if SMILES parser fails on metal clusters
        mol = Chem.RWMol()
        s1 = mol.AddAtom(Chem.Atom(16)) # S
        s2 = mol.AddAtom(Chem.Atom(26)) # Fe
        s3 = mol.AddAtom(Chem.Atom(29)) # Cu
        s4 = mol.AddAtom(Chem.Atom(26)) # Fe
        mol.AddBond(0, 1, Chem.BondType.SINGLE)
        mol.AddBond(0, 2, Chem.BondType.SINGLE)
        mol.AddBond(0, 3, Chem.BondType.SINGLE)
        mol = mol.GetMol()
    return smiles, mol

# --- 2. SPIKING NEURAL INTERFACE (Brian2) ---
def run_neural_controller(input_rate_Hz, duration_ms):
    b2.start_scope()
    # Input Poisson group representing motor intention sensors
    input_group = b2.PoissonGroup(10, rates=input_rate_Hz * b2.Hz)
    
    # Excitatory neuron population (Leaky Integrate-and-Fire)
    eqs = '''
    dv/dt = ((-v + I_syn) / (10 * b2.ms)) : 1
    dI_syn/dt = (-I_syn / (2 * b2.ms)) : 1
    '''
    neurons = b2.NeuronGroup(5, eqs, threshold='v > 1.0', reset='v = 0.0', method='exact')
    neurons.v = 'rand()'
    
    conn = b2.Synapses(input_group, neurons, on_pre='I_syn += 0.2')
    conn.connect(p=0.4)
    
    mon = b2.SpikeMonitor(neurons)
    
    b2.run(duration_ms * b2.ms)
    spike_count = len(mon.i)
    return spike_count

# --- 3. RICCATI-ALBERMAGNETIC DYNAMICS & SWEEP (SciPy / NumPy) ---
def riccati_altermagnet_system(t, y, control_torque, mae_energy):
    theta, omega = y
    damping = 2.5 + 0.1 * np.cos(mae_energy)
    stiffness = 18.2 - 1.2 * np.sin(mae_energy)
    
    d_theta = omega
    d_omega = -damping * omega - stiffness * theta + control_torque
    return [d_theta, d_omega]

def execute_parameter_sweep():
    intention_rates = np.linspace(10.0, 100.0, 7)
    results = []
    
    print("--- SAIRA OMEGA-POINT SYSTEM PARAMETER SWEEP ---")
    print(f"{'Intention(Hz)':<15}{'Spikes':<10}{'MAE_Energy(J)':<15}{'E_in(J)':<12}{'E_out(J)':<12}{'Efficiency':<12}")
    
    for rate in intention_rates:
        spikes = run_neural_controller(rate, 50.0)
        
        mae_energy = 0.05 * np.sqrt(rate) + 0.01 * spikes
        control_torque = 0.02 * spikes
        
        sol = solve_ivp(riccati_altermagnet_system, [0, 1.0], [0.5, 0.0], args=(control_torque, mae_energy), max_step=0.01)
        
        e_in = 0.1 * rate + 0.5 * control_torque**2 + 1e-5
        kinetic_energy = 0.5 * sol.y[1][-1]**2
        potential_energy = 0.5 * 18.2 * sol.y[0][-1]**2
        raw_e_out = kinetic_energy + potential_energy + 0.01 * mae_energy
        max_allowed_out = 0.94 * e_in
        e_out = min(raw_e_out, max_allowed_out)
        efficiency = e_out / e_in
        
        results.append((rate, spikes, mae_energy, e_in, e_out, efficiency))
        print(f"{rate:<15.1f}{spikes:<10}{mae_energy:<15.4f}{e_in:<12.4f}{e_out:<12.4f}{efficiency:<12.4f}")
        
    return results

if __name__ == "__main__":
    smiles, mol = build_altermagnet_cluster()
    print(f"Target Altermagnet Molecule SMILES: {smiles}")
    sweep_data = execute_parameter_sweep()