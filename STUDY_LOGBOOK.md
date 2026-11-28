# Study Logbook — Deep Neural Cryptography (Paper Walkthrough & Code Guide)

This logbook explains **what each part of the code does** and **how it maps to the EUROCRYPT 2026 paper** (*Deep Neural Cryptography* by Gerault, Hambitzer, Ronen, and Shamir), so you can explain every file and equation clearly to your professor.

---

## Big Picture (30-Second Pitch for Your Professor)

1. **The Problem:** Cryptography works on **discrete bits** (`0` and `1`), while a neural network (DNN) is an **analog computer** made of linear layers and `ReLU(x) = max(0, x)` that accepts **any real number** (like `0.01`, `-0.1`, or `0.9`).
2. **What We Built Earlier (Pages 1–14):** Using **Algorithm 1** (`compiler.py`), we compiled AES-128's truth tables (`S-Box`, `MUL2`, `MUL3`) into exact ReLU "corner networks" (`aes.py`), and verified bit-for-bit **Correctness** (Definition 4) on `0/1` inputs (`test_aes.py`).
3. **What We Added Now (Pages 14–27):**
   - **Continuous Forward Pass (`aes.py`):** Removed integer thresholding so real-valued perturbations propagate through the ReLU network just like the paper's `NN_AES`.
   - **Two Linear-Time Key-Recovery Attacks (`attack.py`):** Showed that even though `NN_AES` is 100% correct on `0/1` inputs, feeding it tiny real-valued perturbations recovers the **entire 128-bit secret key**.
   - **Provably Secure Defense (`defense.py`):** Wrapped `NN_AES` with **Algorithm 7** (`STEP_{1/3}` + `RECT_{1/3}` masking), which preserves 100% binary correctness while making **both attacks fail completely** (0 key bits leaked).

---

## Step 1: Continuous `NN_AES` (`aes.py`)

### Why We Needed `nn_aes_encrypt_bits`
- In our earlier `aes_encrypt_block()`, `run_network()` rounded outputs back to `0` or `1` integers (`if value > 0: 1 else: 0`) and `add_round_key()` used Python's integer `^`.
- That hid the analog behavior! In the paper's **Algorithm 2 (`NN_AES`)**, every operation is pure linear + ReLU arithmetic on **128 real numbers**:
  - **AddRoundKey (`nn_xor_bit`, Section 4.1):**
    $$\text{NN}_{\text{XOR}}(x, y) = \text{ReLU}(x - y) + \text{ReLU}(y - x) = |x - y|$$
  - **SubBytes, MUL2, MUL3 (`eval_corner_network_8`, Section 4.2 & 6):**
    Evaluates the exact sum of active **corner functions** (Definition 5):
    $$\text{corner}_b(x) = \text{ReLU}\!\left(\sum_{i: b_i=1} x_i + \sum_{i: b_i=0} (1 - x_i) - k + 1\right)$$
    *(Implementation note: our `eval_corner_network_8` is mathematically identical to `predict(boolean_to_nn(...), x)`, but evaluates the 256 shared corners once using a 4-bit split with exact pruning and a `0/1` fast-path so it runs in seconds in pure Python.)*
  - **MixColumns (`nn_xor4_bit`, Algorithm 3):** Combines the 4 bytes using 4-way XOR corner networks.

---

## Step 2: Key-Recovery Attacks (`attack.py` — Section 7)

### Common Framework: `key_recovery` (Algorithm 4)
- Picks a random binary base plaintext `p`.
- For each unknown key chunk (1 bit at a time for `GenPairs^sym`, or 1 byte at a time for `GenPairs^clip`), generates candidate pairs `(x^v, x'^v)` for every possible key value `v`.
- Queries `C = NN_AES(x^v)` and `C' = NN_AES(x'^v)`.
- **Key Idea:** If `C == C'`, the perturbation was cancelled/blocked in Round 1, which reveals the secret key value `v`! If an unlucky cancellation happens in later rounds (more than 1 candidate matches), it retries with a new random base plaintext `p`.

### Attack 1: `gen_pairs_sym` (Algorithm 5 — Unsanitized Inputs)
- **Target:** The very first `AddRoundKey` (`NN_XOR(p_i, k_i) = |p_i - k_i|`), one bit `i` at a time (`nbits = 1`).
- **How it works:**
  - Test `v = 0`: query `p_i = -ε` and `p'_i = +ε`.
    - If `k_i = 0`: `|0 - (-ε)| = ε` and `|0 - (+ε)| = ε` $\implies$ **Outputs match (`C == C'`)!**
    - If `k_i = 1`: `|1 - (-ε)| = 1 + ε` and `|1 - (+ε)| = 1 - ε` $\implies$ **Outputs differ (`C != C'`)!**
  - Test `v = 1`: query `p_i = 1 - ε` and `p'_i = 1 + ε` (symmetrically collides when `k_i = 1`).
- **Complexity:** Linear in key size — only `128 × 2 = 256` pairs (`512` queries) per base plaintext!
- **Why `ε = 0.01` beats `ε = 0.1` (Section 8.2):** At `ε = 0.1`, internal values can drift near `0.5` across rounds and cause occasional accidental cancellations in S-Boxes (~0.3% bit failure rate, needing 2–3 base plaintexts). At `ε = 0.01`, values stay close to `0` and `1`, eliminating cancellations.

### Attack 2: `gen_pairs_clip` (Algorithm 6 — Partially Sanitized `[0, 1]` Inputs)
- **Why naive sanitization fails (`ClippedReLU`):** A defender might try clamping all inputs/outputs to `[0, 1]` using `ClippedReLU(x) = ReLU(x) - ReLU(x - 1)`. This blocks `GenPairs^sym` (because `-ε` gets clipped to `0` and `1 + ε` gets clipped to `1`).
- **How `GenPairs^clip` still breaks it (`nbits = 8`, byte-by-byte):**
  - Instead of going outside `[0, 1]`, it targets **Round 1 SubBytes**.
  - In AES's S-Box, `SBOX(0x52) = 0x00` (`00000000` in binary, where `0x52 = 82`).
  - Because **no output bit is 1** at `0x52`, `0x52` is **not an active corner** for any of the 8 output layers! Any tiny perturbation around `0x52` inside `[0, 1]` is **completely zeroed out by ReLU**.
  - For each candidate key byte `v ∈ {0..255}`, set the plaintext byte to `v ^ 0x52`, and move all 8 bits inward by `ε = 0.1` (`0 -> +ε`, `1 -> 1 - ε`, staying strictly inside `[0, 1]`).
  - Only when `v == k_byte` does the S-Box receive `0x52` and block the perturbation, making `C == C'` after all 10 rounds!

---

## Step 3: Provably Secure Defense (`defense.py` — Section 9, Algorithm 7)

### Why You Can't Just Use an Ideal Step Function
- An ideal step function (`0` if `x < 0.5`, `1` if `x >= 0.5`) has a jump discontinuity at `0.5`, which **cannot** be built out of continuous ReLU neurons.

### How Algorithm 7 (`D_S`) Works Using Only ReLUs
1. **Input Sanitization (`step_1_3`):**
   $$\text{STEP}_{1/3}(x) = 3 \cdot \big(\text{ReLU}(x - \tfrac{1}{3}) - \text{ReLU}(x - \tfrac{2}{3})\big)$$
   - Maps everything `<= 1/3` to exact `0.0`, and everything `>= 2/3` to exact `1.0` ("safe" domain $P_{\text{safe}}$).
   - Leaves a narrow "unsafe" transition zone `(1/3, 2/3)` ($P_{\text{unsafe}}$).
2. **Mask Calculation (`rect_1_3` & `mask_1_3`):**
   $$\text{RECT}_{1/3}(x) = 3 \cdot \big(\text{ReLU}(x) - \text{ReLU}(x - \tfrac{1}{3}) - \text{ReLU}(x - \tfrac{2}{3}) + \text{ReLU}(x - 1)\big)$$
   - Outputs `0` at `0` and `1` (and outside `[0, 1]`), outputs `> 0` on `(0, 1/3) ∪ (2/3, 1)`, and outputs `1` on `[1/3, 2/3]`.
   - `MASK_{1/3}(p) = sum_i RECT_{1/3}(p_i)` is `0` on binary inputs, `> 0` on $P_{\text{safe}} \setminus P_0$, and `>= 1` whenever **even a single input bit** is in the unsafe range `[1/3, 2/3]`.
3. **Output Sanitization & Masking:**
   - Run `c = D(STEP_{1/3}(p))`, sanitize `c' = STEP_{1/3}(c)` (guarantees `c' ∈ [0, 1]^128`), then output `ReLU(c' - MASK_{1/3}(p))`.
   - **Binary inputs:** `STEP_{1/3}(p) = p`, `MASK = 0` $\implies$ **exact AES ciphertext**.
   - **Small perturbations (`±0.01`, `±0.1`):** `STEP_{1/3}` snaps them to `0` or `1` before `D` even sees them! So `(-ε, +ε)` both become `0`, and `(1-ε, 1+ε)` both become `1` — `C == C'` for **both** `v=0` and `v=1`, leaking **zero bits**.
   - **Middle perturbations (`[1/3, 2/3]`):** `MASK >= 1` zeroizes **all 128 output bits** to `0.0` regardless of the key!
   - **Theorem 1 (Perfect Simulation):** Any real-valued query to `D_S` can be simulated using a single binary query to standard AES, proving **zero extra key leakage**.

---

## Likely Professor Questions & Quick Answers

- **Q: Did you train this neural network with gradient descent?**
  - *A:* No. As Section 1 of the paper explains, cryptographic functions cannot be learned via gradient descent because they are designed to look random. Instead, we **compiled** the exact AES truth tables into fixed ReLU weights using Algorithm 1 (`compiler.py`).
- **Q: Why does `GenPairs^sym` use `ε = 0.01` instead of `0.1`?**
  - *A:* At `ε = 0.1`, internal values can approach `0.5` in later rounds and cancel out inside an S-Box (~0.3% bit failure rate). Smaller `ε = 0.01` keeps values near `0` and `1` and eliminates those cancellations.
- **Q: If `ClippedReLU` restricts inputs to `[0, 1]`, why isn't that enough?**
  - *A:* Because `0` and `1` can still be nudged *inward* (`0 + ε`, `1 - ε`) inside `[0, 1]`. `GenPairs^clip` exploits the S-Box preimage of `0x00` (`0x52`), which has no active corners and blocks inward perturbations only when the guessed key byte is right.
- **Q: What is the overhead of the `STEP + RECT` defense?**
  - *A:* Constant depth (+3 layers) and linear neurons (`4` extra ReLUs per input bit, `3` per output bit) — negligible compared to AES's ~128,000+ neurons.
