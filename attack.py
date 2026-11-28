# Algorithms 4, 5, and 6 from "Deep Neural Cryptography" (Section 7)
# Demonstrates linear-time 128-bit key recovery on natural NN_AES:
#   - GenPairs^sym  (Alg. 5): bit-by-bit attack on unsanitized inputs
#   - GenPairs^clip (Alg. 6): byte-by-byte attack on [0, 1] ClippedReLU inputs

import random
import time

from aes import (
    bytes_to_float_bits,
    nn_aes_encrypt_bits,
    prepare_round_key_bits,
)
from compiler import relu
from utils import bits_to_int, int_to_bits

SBOX_ZERO_PREIMAGE = 0x52  # AES_SBOX[0x52] == 0x00 (01010010 in binary)


def clipped_relu(x):
    """Section 7.3 partial sanitization: clips x to [0, 1]."""
    return relu(x) - relu(x - 1.0)


def make_clipped_oracle(oracle):
    """Wrap an oracle with ClippedReLU on both inputs and outputs."""
    def clipped_oracle(p_bits):
        sanitized_in = [clipped_relu(v) for v in p_bits]
        out = oracle(sanitized_in)
        return [clipped_relu(v) for v in out]
    return clipped_oracle


def gen_pairs_sym(base_p, bit_pos, eps=0.01):
    """Algorithm 5 (GenPairs^sym): 2 pairs testing key bit 0 vs 1."""
    x0 = list(base_p)
    x0_prime = list(base_p)
    x0[bit_pos] = -eps
    x0_prime[bit_pos] = eps

    x1 = list(base_p)
    x1_prime = list(base_p)
    x1[bit_pos] = 1.0 - eps
    x1_prime[bit_pos] = 1.0 + eps

    return [(0, x0, x0_prime), (1, x1, x1_prime)]


def gen_pairs_clip(base_p, byte_pos, eps=0.1):
    """Algorithm 6 (GenPairs^clip): 256 pairs staying inside [0, 1]."""
    start = byte_pos * 8
    pairs = []
    for v in range(256):
        target_bits = int_to_bits(v ^ SBOX_ZERO_PREIMAGE)
        xv = list(base_p)
        xv_prime = list(base_p)
        for offset, bit in enumerate(target_bits):
            b = float(bit)
            xv[start + offset] = b
            xv_prime[start + offset] = b + eps if b == 0.0 else b - eps
        pairs.append((v, xv, xv_prime))
    return pairs


def outputs_equal(c1, c2, tol=1e-9):
    """Compare two 128-float ciphertext vectors within floating-point tolerance."""
    for a, b in zip(c1, c2):
        if abs(a - b) > tol:
            return False
    return True


def key_recovery(oracle, gen_pairs_fn, nbits, eps=0.01, max_plaintexts=5, rng=None):
    """Algorithm 4 (KeyRecovery): recovers the 128-bit first round key (= master key).

    Returns (recovered_key_bytes_or_None, stats_dict).
    """
    if rng is None:
        rng = random.Random(42)

    num_positions = 128 // nbits
    remaining = list(range(num_positions))
    recovered_chunks = [None] * num_positions
    queries = 0
    failures = 0
    plaintexts_used = 0

    while remaining and plaintexts_used < max_plaintexts:
        plaintexts_used += 1
        base_p = [float(rng.randint(0, 1)) for _ in range(128)]
        next_remaining = []

        for pos in remaining:
            candidates = []
            for v, x_v, x_v_prime in gen_pairs_fn(base_p, pos, eps):
                c1 = oracle(x_v)
                c2 = oracle(x_v_prime)
                queries += 2
                if outputs_equal(c1, c2):
                    candidates.append(v)

            if len(candidates) == 1:
                recovered_chunks[pos] = candidates[0]
            else:
                failures += 1
                next_remaining.append(pos)

        remaining = next_remaining

    recovered_key = None
    if not remaining:
        if nbits == 1:
            key_bytes = [
                bits_to_int(tuple(recovered_chunks[i : i + 8]))
                for i in range(0, 128, 8)
            ]
            recovered_key = bytes(key_bytes)
        else:
            recovered_key = bytes(recovered_chunks)

    stats = {
        "recovered_positions": num_positions - len(remaining),
        "total_positions": num_positions,
        "plaintexts_used": plaintexts_used,
        "queries": queries,
        "failures": failures,
    }
    return recovered_key, stats


if __name__ == "__main__":
    secret_key = bytes.fromhex("000102030405060708090a0b0c0d0e0f")
    rk_bits = prepare_round_key_bits(secret_key)
    oracle = lambda p: nn_aes_encrypt_bits(p, round_key_bits=rk_bits)

    print("=== Attack 1: GenPairs^sym (Unsanitized, nbits=1, eps=0.01) ===")
    t0 = time.perf_counter()
    rec_sym, stats_sym = key_recovery(oracle, gen_pairs_sym, nbits=1, eps=0.01)
    dt_sym = time.perf_counter() - t0
    print(f"Target key   : {secret_key.hex()}")
    print(f"Recovered key: {rec_sym.hex() if rec_sym else None}")
    print(f"Match: {rec_sym == secret_key} | Stats: {stats_sym} | Time: {dt_sym:.2f}s")

    print("\n=== Attack 2: GenPairs^clip (ClippedReLU [0,1], nbits=8, eps=0.1) ===")
    clipped_oracle = make_clipped_oracle(oracle)
    t0 = time.perf_counter()
    rec_clip, stats_clip = key_recovery(clipped_oracle, gen_pairs_clip, nbits=8, eps=0.1)
    dt_clip = time.perf_counter() - t0
    print(f"Target key   : {secret_key.hex()}")
    print(f"Recovered key: {rec_clip.hex() if rec_clip else None}")
    print(f"Match: {rec_clip == secret_key} | Stats: {stats_clip} | Time: {dt_clip:.2f}s")
