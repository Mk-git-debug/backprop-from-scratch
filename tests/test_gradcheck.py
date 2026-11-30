import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))

from gradcheck import gradient_check

def test_backprop_tanh():
    assert gradient_check(activation="tanh") < 1e-7

def test_backprop_deeper_network():
    assert gradient_check(layer_sizes=(2, 5, 4, 3, 1), activation="tanh") < 1e-7
