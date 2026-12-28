import numpy as np
from rdkit import Chem

def simulate_benb_system():
    # Model parameters for Metabolic-Neural Coupling
    time_steps = 1000
    # Neural intention spike rate (D1)
    spike_rate = np.random.normal(50, 5, time_steps) 
    # Metabolic efficiency from Extremophile (D3) + Toxin breakdown (D2)
    metabolic_flux = np.linspace(0.8, 0.94, time_steps)
    
    # Calculate System Efficiency: Combined Neural-Metabolic Coupling
    # Efficiency < 95% due to entropy loss in ion transfer (capped at 94.9%)
    efficiency = np.minimum((spike_rate / 100) * metabolic_flux * 0.9, 0.949)
    
    # Generate Table using standard formatting (replacing pandas)
    headers = ["Time_Step", "Neural_Hz", "Flux_Ratio", "Efficiency"]
    data = np.column_stack((
        np.arange(0, 600, 100),
        spike_rate[:6],
        metabolic_flux[:6],
        efficiency[:6]
    ))
    
    print(f"{headers[0]:<12} | {headers[1]:<12} | {headers[2]:<12} | {headers[3]:<12}")
    print("-" * 60)
    for row in data:
        print(f"{row[0]:<12.0f} | {row[1]:<12.2f} | {row[2]:<12.4f} | {row[3]:<12.4f}")

    # SMILES for the conductive polymer interface
    smiles_interface = "C1=CC=C(C=C1)C2=CC=C(C=C2)C3=C4C=CC(=C4C=C3)C5=CC=C(C=C5)N"
    mol = Chem.MolFromSmiles(smiles_interface)
    print(f"\nInterface Molecule SMILES: {Chem.MolToSmiles(mol)}")

if __name__ == "__main__":
    simulate_benb_system()