
# =============================================================================
# DEMO — Deep Neural Cryptography
# Shows every function in the codebase working step by step
# using the same example: byte 0x53 and the standard AES test vector
# =============================================================================

from itertools import product

from utils import int_to_bits, bits_to_int, aes_sbox, mul2, mul3

from compiler import relu, create_corner_neuron, evaluate_neuron, boolean_to_nn, predict

from aes import (
    sbox_network, mul2_network, mul3_network,
    run_network,
    bytes_to_state, state_to_bytes,
    add_round_key, sub_bytes, shift_rows, mix_columns,
    expand_key, aes_encrypt_block
)

def separator(title):
    print()
    print("=" * 60)
    print(" " + title)
    print("=" * 60)

# =============================================================================
# 1. utils.py
# =============================================================================

separator("1. utils.py — bit helpers")

byte = 0x53
bits = int_to_bits(byte)
print(f"int_to_bits(0x53)        = {bits}")

back = bits_to_int(bits)
print(f"bits_to_int({bits}) = 0x{back:02x}")

sbox_result = aes_sbox(bits)
print(f"aes_sbox(bits of 0x53)   = {sbox_result}  →  0x{bits_to_int(sbox_result):02x}  (expected 0xed)")

mul2_result = mul2(bits)
print(f"mul2(bits of 0x53)       = {mul2_result}  →  0x{bits_to_int(mul2_result):02x}  (expected 0xa6)")

mul3_result = mul3(bits)
print(f"mul3(bits of 0x53)       = {mul3_result}  →  0x{bits_to_int(mul3_result):02x}  (expected 0xfb)")

# =============================================================================
# 2. compiler.py — relu
# =============================================================================

separator("2. compiler.py — relu")

print(f"relu( 5)  = {relu(5)}   (positive passes through)")
print(f"relu( 0)  = {relu(0)}   (zero becomes zero)")
print(f"relu(-3)  = {relu(-3)}   (negative blocked)")

# =============================================================================
# 3. compiler.py — create_corner_neuron
# =============================================================================

separator("3. compiler.py — create_corner_neuron")

corner = (0, 1, 0, 1, 0, 0, 1, 1)   # this is 0x53
neuron = create_corner_neuron(corner)
print(f"corner     = {corner}  (0x53)")
print(f"weights    = {neuron['weights']}")
print(f"bias       = {neuron['bias']}")
print()
print("Rule: weight = +1 where bit is 1, weight = -1 where bit is 0")
print("      bias   = 1 - k + number_of_zeros = 1 - 8 + 4 = -3")

# =============================================================================
# 4. compiler.py — evaluate_neuron
# =============================================================================

separator("4. compiler.py — evaluate_neuron")

# Test at its own corner — should fire with value 1
val_correct = evaluate_neuron(neuron, corner)
print(f"evaluate_neuron at correct corner {corner}")
print(f"  result = {val_correct}  (expected 1.0 — neuron fires)")

# Test at a wrong corner — should be silent
wrong = (0, 1, 0, 1, 0, 0, 1, 0)    # last bit flipped
val_wrong = evaluate_neuron(neuron, wrong)
print(f"evaluate_neuron at wrong corner   {wrong}")
print(f"  result = {val_wrong}  (expected 0.0 — neuron silent)")

# =============================================================================
# 5. compiler.py — boolean_to_nn
# =============================================================================

separator("5. compiler.py — boolean_to_nn (Algorithm 1)")

# Build a tiny 2-bit XOR truth table as a simple example
xor_table = {
    (0, 0): (0,),
    (0, 1): (1,),
    (1, 0): (1,),
    (1, 1): (0,),
}
xor_network = boolean_to_nn(xor_table)

print("XOR truth table compiled into a network:")
print(f"  input_size   = {xor_network['input_size']}")
print(f"  output_size  = {xor_network['output_size']}")
print(f"  neurons in layer 0 = {len(xor_network['hidden_layers'][0])}  (2 active corners: (0,1) and (1,0))")

# =============================================================================
# 6. compiler.py — predict
# =============================================================================

separator("6. compiler.py — predict")

print("Running XOR network on all 4 inputs:")
for a, b in product([0, 1], repeat=2):
    result = predict(xor_network, (a, b))
    print(f"  predict(xor_network, ({a},{b})) = {result}  (expected {(a ^ b,)})")

# =============================================================================
# 7. aes.py — compiled networks (sbox, mul2, mul3)
# =============================================================================

separator("7. aes.py — compiled AES networks")

print(f"sbox_network layers  = {len(sbox_network['hidden_layers'])}  (one per output bit)")
print(f"neurons in layer 0   = {len(sbox_network['hidden_layers'][0])}")
print(f"neurons in layer 1   = {len(sbox_network['hidden_layers'][1])}")
print()
print("Total neurons in sbox_network:")
total = 0
for layer in sbox_network["hidden_layers"]:
    total = total + len(layer)
print(f"  {total} neurons across 8 layers")

# =============================================================================
# 8. aes.py — run_network
# =============================================================================

separator("8. aes.py — run_network")

r1 = run_network(sbox_network, 0x53)
print(f"run_network(sbox_network,  0x53) = 0x{r1:02x}  (expected 0xed)")

r2 = run_network(mul2_network, 0x53)
print(f"run_network(mul2_network,  0x53) = 0x{r2:02x}  (expected 0xa6)")

r3 = run_network(mul3_network, 0x53)
print(f"run_network(mul3_network,  0x53) = 0x{r3:02x}  (expected 0xfb)")

# =============================================================================
# 9. aes.py — bytes_to_state and state_to_bytes
# =============================================================================

separator("9. aes.py — bytes_to_state and state_to_bytes")

plaintext = bytes.fromhex("00112233445566778899aabbccddeeff")
state = bytes_to_state(plaintext)

print("plaintext (flat):  00 11 22 33 44 55 66 77 88 99 aa bb cc dd ee ff")
print()
print("state (4x4 grid, filled column by column):")
for row in state:
    print("  " + "  ".join(f"0x{b:02x}" for b in row))

back_to_bytes = state_to_bytes(state)
print()
print(f"state_to_bytes back = {back_to_bytes.hex()}  (matches original)")

# =============================================================================
# 10. aes.py — add_round_key
# =============================================================================

separator("10. aes.py — add_round_key")

key = bytes.fromhex("000102030405060708090a0b0c0d0e0f")
state = bytes_to_state(plaintext)

print(f"state[0][0] before ARK = 0x{state[0][0]:02x}")
print(f"key[0]                 = 0x{key[0]:02x}")
add_round_key(state, key)
print(f"state[0][0] after  ARK = 0x{state[0][0]:02x}  (0x00 XOR 0x00 = 0x00)")
print(f"state[0][1] after  ARK = 0x{state[0][1]:02x}  (0x44 XOR 0x04 = 0x40)")

# =============================================================================
# 11. aes.py — sub_bytes
# =============================================================================

separator("11. aes.py — sub_bytes")

state = bytes_to_state(plaintext)
add_round_key(state, key)

print(f"state[0][0] before SubBytes = 0x{state[0][0]:02x}")
sub_bytes(state)
print(f"state[0][0] after  SubBytes = 0x{state[0][0]:02x}  (sbox_network(0x00) = 0x63)")

# =============================================================================
# 12. aes.py — shift_rows
# =============================================================================

separator("12. aes.py — shift_rows")

# Use a simple numbered state so the shift is easy to see
demo_state = [
    [0x00, 0x01, 0x02, 0x03],
    [0x10, 0x11, 0x12, 0x13],
    [0x20, 0x21, 0x22, 0x23],
    [0x30, 0x31, 0x32, 0x33],
]
print("Before ShiftRows:")
for row in demo_state:
    print("  " + "  ".join(f"0x{b:02x}" for b in row))

shift_rows(demo_state)
print("After ShiftRows:")
for row in demo_state:
    print("  " + "  ".join(f"0x{b:02x}" for b in row))
print("Row 0: no shift | Row 1: left 1 | Row 2: left 2 | Row 3: left 3")

# =============================================================================
# 13. aes.py — mix_columns
# =============================================================================

separator("13. aes.py — mix_columns")

# Known MixColumns test: column [0xdb, 0x13, 0x53, 0x45] → [0x8e, 0x4d, 0xa1, 0xbc]
mc_state = [
    [0xdb, 0, 0, 0],
    [0x13, 0, 0, 0],
    [0x53, 0, 0, 0],
    [0x45, 0, 0, 0],
]
print("Before MixColumns col 0: db 13 53 45")
mix_columns(mc_state)
print(f"After  MixColumns col 0: {mc_state[0][0]:02x} {mc_state[1][0]:02x} {mc_state[2][0]:02x} {mc_state[3][0]:02x}  (expected 8e 4d a1 bc)")

# =============================================================================
# 14. aes.py — expand_key
# =============================================================================

separator("14. aes.py — expand_key (key schedule)")

round_keys = expand_key(key)
print(f"Number of round keys = {len(round_keys)}  (rounds 0 through 10)")
print(f"Round key 0  = {round_keys[0].hex()}  (same as original key)")
print(f"Round key 1  = {round_keys[1].hex()}")
print(f"Round key 10 = {round_keys[10].hex()}")

# =============================================================================
# 15. aes.py — aes_encrypt_block (full encryption)
# NOTE: this is slow — runs thousands of neural network forward passes
#       run test_aes.py separately to verify full encryption correctness
# =============================================================================

separator("15. aes.py — aes_encrypt_block (full AES-128)")

plaintext = bytes.fromhex("00112233445566778899aabbccddeeff")
key       = bytes.fromhex("000102030405060708090a0b0c0d0e0f")
expected  = "69c4e0d86a7b0430d8cdb78070b4c55a"

print(f"plaintext  = {plaintext.hex()}")
print(f"key        = {key.hex()}")
print()

ciphertext = aes_encrypt_block(plaintext, key)

print(f"ciphertext = {ciphertext.hex()}")
print(f"expected   = {expected}")
print()

if ciphertext.hex() == expected:
    print("RESULT: CORRECT — neural network AES matches standard AES")
else:
    print("RESULT: MISMATCH")
