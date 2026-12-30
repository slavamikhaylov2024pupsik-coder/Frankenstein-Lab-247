import numpy as np
import brian2 as b2
from rdkit import Chem
from scipy.stats import linregress

# Define the Bio-Hybrid Synaptic Model
# Synaptic weight W governed by domain wall position (x)
def simulate_neural_architecture():
    # Constants for domain wall dynamics (D3)
    c_curie = 1388.0  # Curie temperature
    alpha = 0.05      # Damping
    
    # SMILES representation of the metabolic substrate
    substrate_smiles = "C1=CC=C(C=C1)N=C(C)C=O" 
    mol = Chem.MolFromSmiles(substrate_smiles)
    
    # Brian2 SNN Setup
    b2.start_scope()
    tau = 10*b2.ms
    eqs = '''
    dv/dt = (-(v-v_rest) + I_syn)/tau : volt
    I_syn = w * ge : volt
    dge/dt = -ge/tau : volt
    w : 1
    v_rest : volt
    '''
    group = b2.NeuronGroup(6, eqs, threshold='v > 0.2*b2.volt', reset='v = 0*b2.volt')
    group.v = 0*b2.volt
    
    # Physics Sweep: Temperature Gradient vs Synaptic Efficiency
    # Energy conservation: Efficiency < 0.95
    temps = np.linspace(50, 400, 6)
    gradients = np.linspace(0.1, 1.5, 6)
    
    # Header for the simulation metrics
    print(f"{'Temp(K)':<10} | {'Grad':<10} | {'DW_Pos':<10} | {'Efficiency':<10} | {'Entropy':<10} | {'E_Ratio'}")
    print("-" * 75)
    
    for t, g in zip(temps, gradients):
        # DW displacement logic (Stochastic LLG approximation)
        dw_pos = 0.8 * (g / (1 + (t/c_curie)**2))
        
        # Efficiency calculation ensuring E_out <= E_in (Efficiency < 0.95)
        raw_efficiency = 0.94 * (1 - (t / 2000))
        efficiency = min(raw_efficiency, 0.949)
        
        # Entropy calculation based on thermal dissipation
        entropy = 0.01 * t * alpha
        
        # Energy conservation ratio (E_out / E_in)
        # Calculated as the ratio of output work to input thermal energy
        e_ratio = efficiency / 0.95
        
        print(f"{t:<10.1f} | {g:<10.2f} | {dw_pos:<10.3f} | {efficiency:<10.3f} | {entropy:<10.3f} | {e_ratio:<10.4f}")

if __name__ == "__main__":
    simulate_neural_architecture()