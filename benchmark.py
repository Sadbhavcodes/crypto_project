# Lean Benchmark for "Deep Neural Cryptography" (Section 8 & Appendix B)
# Reproduces the paper's Table 1 (attack success / failures) and
# Table 2 (unprotected vs. protected inference overhead) in pure Python.

import random
import time

from aes import (
    bytes_to_float_bits,
    nn_aes_encrypt_bits,
    prepare_round_key_bits,
)
from attack import (
    gen_pairs_clip,
    gen_pairs_sym,
    key_recovery,
    make_clipped_oracle,
)
from defense import make_protected_oracle


def random_key(rng):
    return bytes(rng.randint(0, 255) for _ in range(16))


def bench_attack(name, gen_pairs_fn, nbits, eps, num_keys, use_clipped=False, seed=123):
    rng = random.Random(seed)
    np_counts = {1: 0, 2: 0, 3: 0, 4: 0}
    more_than_4 = 0
    total_failures = 0
    recovered_all = 0
    t0 = time.perf_counter()

    for k_idx in range(num_keys):
        key = random_key(rng)
        rk_bits = prepare_round_key_bits(key)
        oracle = lambda p, rk=rk_bits: nn_aes_encrypt_bits(p, round_key_bits=rk)
        if use_clipped:
            oracle = make_clipped_oracle(oracle)

        rec_key, stats = key_recovery(
            oracle,
            gen_pairs_fn,
            nbits=nbits,
            eps=eps,
            max_plaintexts=5,
            rng=random.Random(seed + k_idx + 1),
        )
        if rec_key == key:
            recovered_all += 1
        np_used = stats["plaintexts_used"]
        if np_used in np_counts:
            np_counts[np_used] += 1
        else:
            more_than_4 += 1
        total_failures += stats["failures"]

    elapsed = time.perf_counter() - t0
    return {
        "name": name,
        "eps": eps,
        "num_keys": num_keys,
        "recovered": recovered_all,
        "np_1": np_counts[1],
        "np_2": np_counts[2],
        "np_3": np_counts[3],
        "np_4": np_counts[4],
        "failures": total_failures,
        "time_s": elapsed,
    }


def bench_overhead(num_blocks=200, seed=999):
    rng = random.Random(seed)
    key = random_key(rng)
    rk_bits = prepare_round_key_bits(key)
    raw_oracle = lambda p: nn_aes_encrypt_bits(p, round_key_bits=rk_bits)
    safe_oracle = make_protected_oracle(raw_oracle)

    plaintexts = [
        bytes_to_float_bits(bytes(rng.randint(0, 255) for _ in range(16)))
        for _ in range(num_blocks)
    ]

    # Warm-up
    raw_oracle(plaintexts[0])
    safe_oracle(plaintexts[0])

    t0 = time.perf_counter()
    for p in plaintexts:
        raw_oracle(p)
    t_unprot = time.perf_counter() - t0

    t0 = time.perf_counter()
    for p in plaintexts:
        safe_oracle(p)
    t_prot = time.perf_counter() - t0

    total_bits = num_blocks * 128
    return {
        "num_blocks": num_blocks,
        "unprot_s": t_unprot,
        "prot_s": t_prot,
        "unprot_kbps": (total_bits / t_unprot) / 1000.0,
        "prot_kbps": (total_bits / t_prot) / 1000.0,
        "overhead_pct": ((t_prot - t_unprot) / t_unprot) * 100.0,
    }


if __name__ == "__main__":
    NUM_SYM_KEYS = 6
    NUM_CLIP_KEYS = 1
    NUM_BENCH_BLOCKS = 200

    print("=== Section 8: Key-Recovery Attack Benchmark (Lean Table 1) ===", flush=True)
    rows = [
        bench_attack("GenPairs^sym", gen_pairs_sym, nbits=1, eps=0.1, num_keys=NUM_SYM_KEYS),
        bench_attack("GenPairs^sym", gen_pairs_sym, nbits=1, eps=0.01, num_keys=NUM_SYM_KEYS),
        bench_attack("GenPairs^clip", gen_pairs_clip, nbits=8, eps=0.1, num_keys=NUM_CLIP_KEYS, use_clipped=True),
    ]

    print(
        f"{'Attack':<15} {'eps':<6} {'#K':<4} {'OK':<4} {'np=1':<5} {'np=2':<5} {'np=3':<5} {'np=4':<5} {'Failures':<9} {'Time(s)':<8}",
        flush=True,
    )
    print("-" * 74, flush=True)
    for r in rows:
        print(
            f"{r['name']:<15} {r['eps']:<6} {r['num_keys']:<4} {r['recovered']:<4} "
            f"{r['np_1']:<5} {r['np_2']:<5} {r['np_3']:<5} {r['np_4']:<5} "
            f"{r['failures']:<9} {r['time_s']:<8.2f}",
            flush=True,
        )

    print("\n=== Appendix B: Unprotected vs. Protected Overhead (Lean Table 2) ===", flush=True)
    oh = bench_overhead(num_blocks=NUM_BENCH_BLOCKS)
    print(f"Blocks tested        : {oh['num_blocks']} (128-bit binary inputs)", flush=True)
    print(f"Unprotected NN_AES   : {oh['unprot_s']:.3f}s ({oh['unprot_kbps']:.2f} kbps)", flush=True)
    print(f"Protected D_S        : {oh['prot_s']:.3f}s ({oh['prot_kbps']:.2f} kbps)", flush=True)
    print(f"Defense overhead     : +{oh['overhead_pct']:.2f}%", flush=True)
