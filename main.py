from itertools import product
from utils import aes_sbox
from compiler import predict
from aes import sbox_network

correct = 0

for bits in product([0, 1], repeat=8):
    if predict(sbox_network, bits) == aes_sbox(bits):
        correct = correct + 1

print(f"Correct: {correct}/256")

# Inspect network structure
print(sbox_network["input_size"])
print(sbox_network["output_size"])

for i in range(len(sbox_network["hidden_layers"])):
    layer = sbox_network["hidden_layers"][i]
    print(i, len(layer))
