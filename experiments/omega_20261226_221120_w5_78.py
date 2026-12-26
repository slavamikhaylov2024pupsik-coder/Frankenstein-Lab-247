import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

smiles_nicotine = "CN1CCC[C@H]1C2=CN=CC=C2"
smiles_pah = "c1ccc2cc3ccc4cc5ccc6cc7ccc8