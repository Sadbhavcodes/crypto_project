# Algorithm 7 from "Deep Neural Cryptography" (Section 9)
# Secure Blackbox Transformation D_S: wraps any DNN implementation D with:
#   1. Input sanitization:  STEP_{1/3}(p)
#   2. Masking calculation: MASK_{1/3}(p) = sum_i RECT_{1/3}(p_i)
#   3. Output sanitization: STEP_{1/3}(c)
#   4. Output masking:      c_masked = ReLU(c' - MASK_{1/3}(p))

import time

from aes import (
    bytes_to_float_bits,
    float_bits_to_bytes,
    nn_aes_encrypt_bits,
    prepare_round_key_bits,
)
from attack import (
    gen_pairs_clip,
    gen_pairs_sym,
    key_recovery,
    make_clipped_oracle,
)
from compiler import relu

_ONE_THIRD = 1.0 / 3.0
_TWO_THIRDS = 2.0 / 3.0


def step_1_3(x):
    """Section 9.2 approximate step function: maps <=1/3 to 0, >=2/3 to 1."""
    return 3.0 * (relu(x - _ONE_THIRD) - relu(x - _TWO_THIRDS))


def rect_1_3(x):
    """Section 9.3 approximate rectangular function: 1 on [1/3, 2/3], 0 outside [0, 1]."""
    return 3.0 * (
        relu(x)
        - relu(x - _ONE_THIRD)
        - relu(x - _TWO_THIRDS)
        + relu(x - 1.0)
    )


def mask_1_3(p_bits):
    """MASK_{1/3}(p): 0 on {0,1}^n, >0 on P_safe\\P_0, >=1 on P_unsafe."""
    return sum(rect_1_3(pi) for pi in p_bits)


def make_protected_oracle(oracle):
    """Algorithm 7: wrap an arbitrary DNN oracle D into provably secure D_S."""
    def protected_oracle(p_bits):
        p_prime = [step_1_3(pi) for pi in p_bits]
        mask = mask_1_3(p_bits)
        c = oracle(p_prime)
        c_prime = [step_1_3(ci) for ci in c]
        return [relu(ci - mask) for ci in c_prime]
    return protected_oracle


if __name__ == "__main__":
    plaintext = bytes.fromhex("00112233445566778899aabbccddeeff")
    secret_key = bytes.fromhex("000102030405060708090a0b0c0d0e0f")
    expected = bytes.fromhex("69c4e0d86a7b0430d8cdb78070b4c55a")

    rk_bits = prepare_round_key_bits(secret_key)
    raw_oracle = lambda p: nn_aes_encrypt_bits(p, round_key_bits=rk_bits)
    safe_oracle = make_protected_oracle(raw_oracle)

    print("=== 1. Correctness Check (Binary Inputs, FIPS-197) ===")
    ct_bits = safe_oracle(bytes_to_float_bits(plaintext))
    ct_bytes = float_bits_to_bytes(ct_bits)
    print(f"Protected NN_AES ciphertext: {ct_bytes.hex()}")
    print(f"Expected FIPS-197          : {expected.hex()}")
    assert ct_bytes == expected, "Protected NN_AES failed binary correctness!"
    print("RESULT: EXACT MATCH on binary inputs.\n")

    print("=== 2. Attack 1 (GenPairs^sym) against Protected NN_AES ===")
    t0 = time.perf_counter()
    rec_sym, stats_sym = key_recovery(
        safe_oracle, gen_pairs_sym, nbits=1, eps=0.01, max_plaintexts=2
    )
    print(f"Recovered key: {rec_sym} | Stats: {stats_sym} | Time: {time.perf_counter() - t0:.2f}s")

    print("\n=== 3. Attack 2 (GenPairs^clip) against Protected NN_AES ===")
    t0 = time.perf_counter()
    rec_clip, stats_clip = key_recovery(
        make_clipped_oracle(safe_oracle),
        gen_pairs_clip,
        nbits=8,
        eps=0.1,
        max_plaintexts=1,
    )
    print(f"Recovered key: {rec_clip} | Stats: {stats_clip} | Time: {time.perf_counter() - t0:.2f}s")
