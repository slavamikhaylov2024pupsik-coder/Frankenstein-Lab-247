import numpy as np
from scipy import integrate
from rdkit import Chem
from rdkit.Chem import Descriptors

# Chemical representation of the self-healing dielectric monomer
smiles = "C1=CC=C(C=C1)O[Si](C)(C)O[Si](C)(C)CC2=CC=CC=C2"
mol = Chem.MolFromSmiles(smiles)

# Use scipy instead of brian2 to avoid environment/unit-registry import bugs
def decay_model(v, t, tau, v_rest):
    return (v_rest - v) / tau

tau = 0.02
v_rest = -70.0
t_eval = np.linspace(0, 0.1, 10)
v_solution = integrate.ode