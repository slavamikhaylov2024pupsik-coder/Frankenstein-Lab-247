import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2
from brian2 import ms, NeuronGroup

def simulate_neural_architecture():
    materials = {
        "Au-Dielectric-Grating": {"LIDT": 0.85, "Efficiency": 0.92, "Spin_Coupling": 0.12},
        "Thermo-Stable-Polymer": {"LIDT": 0.94, "Efficiency": 0.88, "Spin_Coupling": 0.05},
        "Hybrid-Metamaterial": {"LIDT": 0.91, "Efficiency": 0.948, "Spin_Coupling": 0.22},
        "Graphene-Oxide-Film": {"LIDT": 0.89, "Efficiency": 0.91, "Spin_Coupling": 0.18},
        "Silica-Nanoparticle": {"LIDT": 0.96, "Efficiency": 0.85, "Spin_Coupling": 0.08}
    }
    
    header = f"{'Material':<25} | {'LIDT':<8} | {'Eff':<8} | {'Spin':<8}"
    print(header)
    print("-" * len(header))
    for name, p in materials.items():
        print(f"{name:<25} | {p['LIDT']:<8.2f} | {p['Efficiency']:<8.3f} | {p['Spin_Coupling']:<8.2f}")

simulate_neural_architecture()

core_molecule = "C1=CC=C(C=C1)P(C2=CC=CC=C2)C3=CC=CC=C3"
mol = Chem.MolFromSmiles(core_molecule)
print(f"\nSMILES Core: {Chem.MolToSmiles(mol)}")
print(f"Molecular Weight: {Descriptors.MolWt(mol):.2f}")

tau = 20 * ms
eqs = '''
dv/dt = (-(v) + I_spin)/tau : 1
I_spin : 1
'''
neuron = NeuronGroup(1, eqs, method='exact')
print(f"\nBrian2 Neuron Group initialized with tau={tau}")