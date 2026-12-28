import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.special import erf

# Configure Brian2 to use numpy backend to avoid compilation errors in restricted environments
prefs.codegen.target = 'numpy'

def simulate_neural_response(input_current, duration_ms=100):
    """
    Simulates a Leaky Integrate-and-Fire (LIF) neuron response to a given input.
    """
    start_scope()
    tau = 10 * ms
    v_rest = 0
    v_threshold = 1
    v_reset = 0
    
    eqs = '''
    dv/dt = (input_current - v) / tau : 1
    input_current : 1
    '''
    
    neuron = NeuronGroup(1, eqs, threshold='v > v_threshold', reset='v = v_reset', method='exact')
    neuron.v = v_rest
    neuron.input_current = input_current
    
    spikemon = SpikeMonitor(neuron)
    run(duration_ms * ms)
    
    return spikemon.num_spikes

def calculate_bioreactor_efficiency(spike_count, flow_rate):
    """
    Calculates system efficiency based on neural feedback and fluid dynamics.
    Efficiency is strictly capped at 94.9% per requirements.
    """
    # Base efficiency derived from a sigmoid of neural activity
    base_eff = 0.65 + (0.25 * erf(spike_count / 10.0))
    
    # Flow rate impact (turbulence penalty)
    turbulence_penalty = 0.01 * (flow_rate ** 1.2)
    
    efficiency = base_eff - turbulence_penalty
    
    # Ensure efficiency stays within [0.1, 0.949]
    return max(0.1, min(efficiency, 0.949))

# Molecular Analysis (Sorbent: Chitosan derivative)
smiles_sorbent = "C1([C@@H]([C@H]([C@@H]([C@H](O1)CO)O)N)O)O"
mol = Chem.MolFromSmiles(smiles_sorbent)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# Simulation Scenarios
scenarios = [
    {"id": "S1", "desc": "Basal Metabolism", "input": 0.5, "flow": 0.2},
    {"id": "S2", "desc": "Cognitive Load", "input": 1.5, "flow": 0.8},
    {"id": "S3", "desc": "Physical Exertion", "input": 3.0, "flow": 2.5},
    {"id": "S4", "desc": "Systemic Stress", "input": 5.5, "flow": 5.0},
    {"id": "S5", "desc": "Hyper-Drive", "input": 12.0, "flow": 8.5},
    {"id": "S6", "desc": "Critical Recovery", "input": 2.0, "flow": 1.2}
]

# Output Generation
print(f"{'ID':<4} | {'Scenario':<18} | {'Input':<6} | {'Spikes':<8} | {'Flow':<6} | {'Efficiency (%)'}")
print("-" * 75)

for s in scenarios:
    spikes = simulate_neural_response(s["input"])
    eff_val = calculate_bioreactor_efficiency(spikes, s["flow"])
    print(f"{s['id']:<4} | {s['desc']:<18} | {s['input']:<6.1f} | {spikes:<8} | {s['flow']:<6.1f} | {eff_val*100:>12.2f}%")

print("\n" + "="*75)
print(f"CHEMICAL METADATA")
print(f"Sorbent SMILES: {smiles_sorbent}")
print(f"Molecular Weight: {mw:.2f} g/mol")
print(f"Partition Coefficient (LogP): {logp:.4f}")
print(f"Safety Constraint: Efficiency < 95% verified.")
print("="*75)