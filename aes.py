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



# ── Continuous Neural AES (float-bit forward pass for Sections 7–9) ───────────
# Unlike aes_encrypt_block() above (which thresholds outputs back to 0/1 ints),
# nn_aes_encrypt_bits() keeps all 128 state values as real floats so small
# perturbations (e.g. -0.01, +0.01, 0.9) propagate through the ReLU layers.

from compiler import relu

_ALL_8BIT_INPUTS = list(product((0, 1), repeat=8))
_SBOX_BITS_TABLE = [aes_sbox(bits) for bits in _ALL_8BIT_INPUTS]
_MUL2_BITS_TABLE = [mul2(bits) for bits in _ALL_8BIT_INPUTS]
_MUL3_BITS_TABLE = [mul3(bits) for bits in _ALL_8BIT_INPUTS]


def bytes_to_float_bits(block):
    """Convert a 16-byte block into a list of 128 floats (0.0 or 1.0)."""
    bits = []
    for byte in block:
        for b in int_to_bits(byte):
            bits.append(float(b))
    return bits


def float_bits_to_bytes(bits):
    """Convert 128 binary-valued floats back into 16 bytes."""
    out = []
    for i in range(0, 128, 8):
        byte_bits = tuple(1 if b > 0.5 else 0 for b in bits[i : i + 8])
        out.append(bits_to_int(byte_bits))
    return bytes(out)


def nn_xor_bit(x, y):
    """Section 4.1: NN_XOR(x, y) = ReLU(x - y) + ReLU(y - x) = |x - y|."""
    return relu(x - y) + relu(y - x)


def nn_xor4_bit(x0, x1, x2, x3):
    """4-way XOR corner network (8 active odd-parity corners in {0,1}^4)."""
    if (
        (x0 == 0.0 or x0 == 1.0)
        and (x1 == 0.0 or x1 == 1.0)
        and (x2 == 0.0 or x2 == 1.0)
        and (x3 == 0.0 or x3 == 1.0)
    ):
        return float(int(x0) ^ int(x1) ^ int(x2) ^ int(x3))

    # Sum of corner_b(x) over the 8 corners with odd parity
    n0, n1, n2, n3 = 1.0 - x0, 1.0 - x1, 1.0 - x2, 1.0 - x3
    total = 0.0
    for b0, b1, b2, b3 in (
        (0, 0, 0, 1), (0, 0, 1, 0), (0, 1, 0, 0), (1, 0, 0, 0),
        (0, 1, 1, 1), (1, 0, 1, 1), (1, 1, 0, 1), (1, 1, 1, 0),
    ):
        v = (
            (x0 if b0 else n0)
            + (x1 if b1 else n1)
            + (x2 if b2 else n2)
            + (x3 if b3 else n3)
            - 3.0
        )
        if v > 0.0:
            total += v
    return total


def eval_corner_network_8(bits_table, x):
    """Exact evaluation of Algorithm 1's 8-bit corner network on real inputs x.

    Mathematically identical to predict(boolean_to_nn(table), x), but evaluates
    the 256 shared corners once (split into 4-bit halves with exact pruning)
    and fast-paths exact 0.0/1.0 inputs (proven exact by Definition 5).
    """
    if (
        (x[0] == 0.0 or x[0] == 1.0)
        and (x[1] == 0.0 or x[1] == 1.0)
        and (x[2] == 0.0 or x[2] == 1.0)
        and (x[3] == 0.0 or x[3] == 1.0)
        and (x[4] == 0.0 or x[4] == 1.0)
        and (x[5] == 0.0 or x[5] == 1.0)
        and (x[6] == 0.0 or x[6] == 1.0)
        and (x[7] == 0.0 or x[7] == 1.0)
    ):
        idx = (
            (int(x[0]) << 7) | (int(x[1]) << 6) | (int(x[2]) << 5) | (int(x[3]) << 4)
            | (int(x[4]) << 3) | (int(x[5]) << 2) | (int(x[6]) << 1) | int(x[7])
        )
        t = bits_table[idx]
        return (
            float(t[0]), float(t[1]), float(t[2]), float(t[3]),
            float(t[4]), float(t[5]), float(t[6]), float(t[7]),
        )

    x0, x1, x2, x3, x4, x5, x6, x7 = x
    n0, n1, n2, n3 = 1.0 - x0, 1.0 - x1, 1.0 - x2, 1.0 - x3
    n4, n5, n6, n7 = 1.0 - x4, 1.0 - x5, 1.0 - x6, 1.0 - x7

    hi = [
        (x0 if a & 8 else n0) + (x1 if a & 4 else n1) + (x2 if a & 2 else n2) + (x3 if a & 1 else n3) - 7.0
        for a in range(16)
    ]
    lo = [
        (x4 if b & 8 else n4) + (x5 if b & 4 else n5) + (x6 if b & 2 else n6) + (x7 if b & 1 else n7)
        for b in range(16)
    ]
    lo_max = max(lo)

    o0 = o1 = o2 = o3 = o4 = o5 = o6 = o7 = 0.0
    for a in range(16):
        h = hi[a]
        if h + lo_max <= 0.0:
            continue
        base = a << 4
        for b in range(16):
            v = h + lo[b]
            if v > 0.0:
                out = bits_table[base + b]
                if out[0]: o0 += v
                if out[1]: o1 += v
                if out[2]: o2 += v
                if out[3]: o3 += v
                if out[4]: o4 += v
                if out[5]: o5 += v
                if out[6]: o6 += v
                if out[7]: o7 += v
    return (o0, o1, o2, o3, o4, o5, o6, o7)


def _nn_add_round_key(state_bytes_bits, rk_bits):
    return [
        tuple(nn_xor_bit(state_bytes_bits[b][i], rk_bits[b][i]) for i in range(8))
        for b in range(16)
    ]


def _nn_sub_bytes(state_bytes_bits):
    return [eval_corner_network_8(_SBOX_BITS_TABLE, byte_bits) for byte_bits in state_bytes_bits]


def _nn_shift_rows(s):
    # Column-major 16-byte state: row r, col c is at index r + 4*c
    return [
        s[0], s[5], s[10], s[15],
        s[4], s[9], s[14], s[3],
        s[8], s[13], s[2], s[7],
        s[12], s[1], s[6], s[11],
    ]


def _nn_mix_columns(s):
    out = [None] * 16
    for col in range(4):
        idx = col * 4
        a0, a1, a2, a3 = s[idx], s[idx + 1], s[idx + 2], s[idx + 3]
        m2_0 = eval_corner_network_8(_MUL2_BITS_TABLE, a0)
        m2_1 = eval_corner_network_8(_MUL2_BITS_TABLE, a1)
        m2_2 = eval_corner_network_8(_MUL2_BITS_TABLE, a2)
        m2_3 = eval_corner_network_8(_MUL2_BITS_TABLE, a3)
        m3_0 = eval_corner_network_8(_MUL3_BITS_TABLE, a0)
        m3_1 = eval_corner_network_8(_MUL3_BITS_TABLE, a1)
        m3_2 = eval_corner_network_8(_MUL3_BITS_TABLE, a2)
        m3_3 = eval_corner_network_8(_MUL3_BITS_TABLE, a3)

        out[idx]     = tuple(nn_xor4_bit(m2_0[i], m3_1[i], a2[i], a3[i]) for i in range(8))
        out[idx + 1] = tuple(nn_xor4_bit(a0[i], m2_1[i], m3_2[i], a3[i]) for i in range(8))
        out[idx + 2] = tuple(nn_xor4_bit(a0[i], a1[i], m2_2[i], m3_3[i]) for i in range(8))
        out[idx + 3] = tuple(nn_xor4_bit(m3_0[i], a1[i], a2[i], m2_3[i]) for i in range(8))
    return out


def prepare_round_key_bits(key_bytes):
    """Precompute the 11 round keys as 16x8 float-bit tuples (Algorithm 2 line 1)."""
    round_keys = expand_key(key_bytes)
    return [
        [tuple(float(b) for b in int_to_bits(byte)) for byte in rk]
        for rk in round_keys
    ]


def nn_aes_encrypt_bits(plaintext_bits, key_bytes=None, round_key_bits=None):
    """Algorithm 2 (NN_AES_k): continuous ReLU AES-128 on 128 real-valued bits."""
    if round_key_bits is None:
        if key_bytes is None:
            raise ValueError("Provide either key_bytes or round_key_bits.")
        round_key_bits = prepare_round_key_bits(key_bytes)

    state = [tuple(float(b) for b in plaintext_bits[i : i + 8]) for i in range(0, 128, 8)]

    state = _nn_add_round_key(state, round_key_bits[0])
    for r in range(1, 10):
        state = _nn_sub_bytes(state)
        state = _nn_shift_rows(state)
        state = _nn_mix_columns(state)
        state = _nn_add_round_key(state, round_key_bits[r])

    state = _nn_sub_bytes(state)
    state = _nn_shift_rows(state)
    state = _nn_add_round_key(state, round_key_bits[10])

    return [bit for byte_bits in state for bit in byte_bits]
