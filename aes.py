# Full AES-128 implemented using neural networks compiled by Algorithm 1
# Every sub-operation (SBox, MUL2, MUL3) is a compiled ReLU network

from itertools import product
from utils import aes_sbox, mul2, mul3, int_to_bits, bits_to_int
from compiler import boolean_to_nn, predict

# ── Compile the three AES sub-operations into neural networks ──────────────────
# sbox network is a neural network,to build it we first need a truth table
# product([0,1], repeat=8) produces combinations of 0,1 with size 8 meaning total 256 combinations

# SubBytes: non-linear byte substitution
sbox_truth_table = {}
for bits in product([0, 1], repeat=8):
    sbox_truth_table[bits] = aes_sbox(bits)
sbox_network = boolean_to_nn(sbox_truth_table)

# {
#     (0,0,0,0,0,0,0,0): (0,1,1,0,0,0,1,1),   # 0x00 → 0x63
#     (0,0,0,0,0,0,0,1): (0,1,1,1,1,1,0,0),   # 0x01 → 0x7c
#     ...
#     (0,1,0,1,0,0,1,1): (1,1,1,0,1,1,0,1),   # 0x53 → 0xED
#     ...
#     (1,1,1,1,1,1,1,1): (0,0,0,1,0,1,1,0),   # 0xff → 0x16
# }


# MUL2: multiply by 2 in GF(2^8), used in MixColumns
mul2_truth_table = {}
for bits in product([0, 1], repeat=8):
    mul2_truth_table[bits] = mul2(bits)
mul2_network = boolean_to_nn(mul2_truth_table)

# MUL3: multiply by 3 in GF(2^8), used in MixColumns
mul3_truth_table = {}
for bits in product([0, 1], repeat=8):
    mul3_truth_table[bits] = mul3(bits)
mul3_network = boolean_to_nn(mul3_truth_table)

# ── Helper: run one byte through a compiled network ───────────────────────────

def run_network(network, byte):
    # Convert byte to bits, run through network, convert result back to byte
    bits = int_to_bits(byte)
    output = predict(network, bits)

    result_bits = []
    for value in output:
        if value > 0:
            result_bits.append(1)
        else:
            result_bits.append(0)

    return bits_to_int(tuple(result_bits))

# ── AES state helpers ──────────────────────────────────────────────────────────

def bytes_to_state(block):
    # AES state is a 4x4 matrix of bytes, filled column by column
    state = [[0] * 4 for _ in range(4)]
    for col in range(4):
        for row in range(4):
            state[row][col] = block[row + col * 4]
    return state

def state_to_bytes(state):
    # Read state back out column by column
    result = []
    for col in range(4):
        for row in range(4):
            result.append(state[row][col])
    return bytes(result)

# ── AES round operations ───────────────────────────────────────────────────────

def add_round_key(state, round_key):
    # ARK: XOR every byte of the state with the round key
    for col in range(4):
        for row in range(4):
            state[row][col] = state[row][col] ^ round_key[row + col * 4]

def sub_bytes(state):
    # SB: substitute every byte through the neural S-Box network
    for col in range(4):
        for row in range(4):
            state[row][col] = run_network(sbox_network, state[row][col])

def shift_rows(state):
    # SR: rotate each row left by its row index (no computation, just reordering)
    state[1] = [state[1][1], state[1][2], state[1][3], state[1][0]]
    state[2] = [state[2][2], state[2][3], state[2][0], state[2][1]]
    state[3] = [state[3][3], state[3][0], state[3][1], state[3][2]]

def mix_columns(state):
    # MC: multiply each column by the fixed MixColumns matrix using neural networks
    # Formula per column [a0,a1,a2,a3]:
    #   new_a0 = MUL2(a0) ^ MUL3(a1) ^ a2       ^ a3
    #   new_a1 = a0       ^ MUL2(a1) ^ MUL3(a2) ^ a3
    #   new_a2 = a0       ^ a1       ^ MUL2(a2) ^ MUL3(a3)
    #   new_a3 = MUL3(a0) ^ a1       ^ a2       ^ MUL2(a3)
    for col in range(4):
        a0 = state[0][col]
        a1 = state[1][col]
        a2 = state[2][col]
        a3 = state[3][col]

        state[0][col] = run_network(mul2_network, a0) ^ run_network(mul3_network, a1) ^ a2 ^ a3
        state[1][col] = a0 ^ run_network(mul2_network, a1) ^ run_network(mul3_network, a2) ^ a3
        state[2][col] = a0 ^ a1 ^ run_network(mul2_network, a2) ^ run_network(mul3_network, a3)
        state[3][col] = run_network(mul3_network, a0) ^ a1 ^ a2 ^ run_network(mul2_network, a3)

# ── AES key schedule ───────────────────────────────────────────────────────────

def expand_key(key_bytes):
    # Derives all 11 round keys from the original 16-byte key
    # Uses the S-Box network for SubWord step
    rcon = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36]

    words = []
    for i in range(4):
        words.append(list(key_bytes[i * 4 : i * 4 + 4]))

    for i in range(4, 44):
        temp = words[i - 1][:]

        if i % 4 == 0:
            # RotWord: rotate left by 1
            temp = [temp[1], temp[2], temp[3], temp[0]]
            # SubWord: apply S-Box to each byte using the neural network
            temp = [run_network(sbox_network, b) for b in temp]
            # XOR with round constant
            temp[0] = temp[0] ^ rcon[i // 4 - 1]

        new_word = []
        for j in range(4):
            new_word.append(words[i - 4][j] ^ temp[j])
        words.append(new_word)

    # Group words into 11 round keys of 16 bytes each
    round_keys = []
    for r in range(11):
        rk = []
        for col in range(4):
            for byte in words[r * 4 + col]:
                rk.append(byte)
        round_keys.append(bytes(rk))

    return round_keys

# ── Full AES-128 encryption ────────────────────────────────────────────────────

def aes_encrypt_block(plaintext, key):
    # Encrypts one 16-byte block using AES-128 with neural network sub-operations
    state = bytes_to_state(plaintext)
    round_keys = expand_key(key)

    # Initial round key addition
    add_round_key(state, round_keys[0])

    # 9 full rounds: SubBytes -> ShiftRows -> MixColumns -> AddRoundKey
    for r in range(1, 10):
        sub_bytes(state)
        shift_rows(state)
        mix_columns(state)
        add_round_key(state, round_keys[r])

    # Final round: no MixColumns
    sub_bytes(state)
    shift_rows(state)
    add_round_key(state, round_keys[10])

    return state_to_bytes(state)
