import numpy as np
from brian2 import *
from rdkit import Chem

# Disable unnecessary Brian2 code generation runtime compilation overhead
prefs.codegen.target = 'numpy'

# SMILES representation of the sensing interface: Polystyrene + PFAS complex
smiles_interface = "CC