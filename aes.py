from itertools import product
from utils import aes_sbox, mul2, mul3, int_to_bits, bits_to_int
from compiler import boolean_to_nn, predict


# S-box network
sbox_truth_table = {}
for bits in product([0, 1], repeat=8):
    sbox_truth_table[bits] = aes_sbox(bits)

sbox_network = boolean_to_nn(sbox_truth_table)


# MUL2 and MUL3 networks
mul2_truth_table = {}
for bits in product([0, 1], repeat=8):
    mul2_truth_table[bits] = mul2(bits)

mul2_network = boolean_to_nn(mul2_truth_table)


mul3_truth_table = {}
for bits in product([0, 1], repeat=8):
    mul3_truth_table[bits] = mul3(bits)

mul3_network = boolean_to_nn(mul3_truth_table)


def _nn_sbox(byte):
    bits = int_to_bits(byte)
    outputs = predict(sbox_network, bits)
    return bits_to_int(tuple(1 if value > 0 else 0 for value in outputs))


def _nn_mul2(byte):
    bits = int_to_bits(byte)
    outputs = predict(mul2_network, bits)
    return bits_to_int(tuple(1 if value > 0 else 0 for value in outputs))


def _nn_mul3(byte):
    bits = int_to_bits(byte)
    outputs = predict(mul3_network, bits)
    return bits_to_int(tuple(1 if value > 0 else 0 for value in outputs))


def _bytes_to_state(block):
    state = [[0] * 4 for _ in range(4)]
    for col in range(4):
        for row in range(4):
            state[row][col] = block[row + (col * 4)]
    return state


def _state_to_bytes(state):
    return bytes(state[row][col] for col in range(4) for row in range(4))


def _add_round_key(state, round_key):
    for col in range(4):
        for row in range(4):
            state[row][col] ^= round_key[row + (col * 4)]


def _sub_bytes(state):
    for col in range(4):
        for row in range(4):
            state[row][col] = _nn_sbox(state[row][col])


def _shift_rows(state):
    state[1] = [state[1][1], state[1][2], state[1][3], state[1][0]]
    state[2] = [state[2][2], state[2][3], state[2][0], state[2][1]]
    state[3] = [state[3][3], state[3][0], state[3][1], state[3][2]]


def _mix_columns(state):
    for col in range(4):
        a0 = state[0][col]
        a1 = state[1][col]
        a2 = state[2][col]
        a3 = state[3][col]

        state[0][col] = _nn_mul2(a0) ^ _nn_mul3(a1) ^ a2 ^ a3
        state[1][col] = a0 ^ _nn_mul2(a1) ^ _nn_mul3(a2) ^ a3
        state[2][col] = a0 ^ a1 ^ _nn_mul2(a2) ^ _nn_mul3(a3)
        state[3][col] = _nn_mul3(a0) ^ a1 ^ a2 ^ _nn_mul2(a3)


def _rot_word(word):
    return word[1:] + word[:1]


def _sub_word(word):
    return [_nn_sbox(byte) for byte in word]


def _expand_key(key_bytes):
    words = [list(key_bytes[i:i + 4]) for i in range(0, 16, 4)]
    rcon_values = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36]

    for i in range(4, 44):
        temp = words[i - 1][:]
        if i % 4 == 0:
            temp = _sub_word(_rot_word(temp))
            temp[0] ^= rcon_values[i // 4 - 1]
        words.append([words[i - 4][j] ^ temp[j] for j in range(4)])

    round_keys = []
    for round_index in range(11):
        round_key_bytes = []
        for col in range(4):
            word = words[round_index * 4 + col]
            round_key_bytes.extend(word)
        round_keys.append(bytes(round_key_bytes))
    return round_keys


def aes_encrypt_block(plaintext, key):
    if len(plaintext) != 16 or len(key) != 16:
        raise ValueError("AES-128 expects 16-byte plaintext and key blocks")

    state = _bytes_to_state(plaintext)
    round_keys = _expand_key(key)
    
    _add_round_key(state, round_keys[0])

    for round_index in range(1, 10):
        _sub_bytes(state)
        _shift_rows(state)
        _mix_columns(state)
        _add_round_key(state, round_keys[round_index])

    _sub_bytes(state)
    _shift_rows(state)
    _add_round_key(state, round_keys[10])

    return _state_to_bytes(state)
