import unittest

from aes import (
    _SBOX_BITS_TABLE,
    aes_encrypt_block,
    bytes_to_float_bits,
    eval_corner_network_8,
    float_bits_to_bytes,
    nn_aes_encrypt_bits,
    sbox_network,
)
from compiler import predict


class AESTest(unittest.TestCase):
    def test_aes_128_known_vector(self):
        plaintext = bytes.fromhex("00112233445566778899aabbccddeeff")
        key = bytes.fromhex("000102030405060708090a0b0c0d0e0f")
        expected = bytes.fromhex("69c4e0d86a7b0430d8cdb78070b4c55a")

        self.assertEqual(aes_encrypt_block(plaintext, key), expected)

    def test_continuous_nn_aes_matches_fips_197(self):
        plaintext = bytes.fromhex("00112233445566778899aabbccddeeff")
        key = bytes.fromhex("000102030405060708090a0b0c0d0e0f")
        expected = bytes.fromhex("69c4e0d86a7b0430d8cdb78070b4c55a")

        out_bits = nn_aes_encrypt_bits(bytes_to_float_bits(plaintext), key_bytes=key)
        self.assertEqual(float_bits_to_bytes(out_bits), expected)

    def test_eval_corner_network_matches_compiler_predict(self):
        test_vectors = [
            (0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0),
            (0.1, 0.9, 0.2, 0.8, 0.0, 0.1, 0.95, 0.05),
            (-0.1, 1.1, 0.0, 1.0, 0.3, -0.2, 1.0, 0.0),
        ]
        for x in test_vectors:
            expected = predict(sbox_network, x)
            actual = eval_corner_network_8(_SBOX_BITS_TABLE, x)
            for a, b in zip(actual, expected):
                self.assertAlmostEqual(a, b, places=10)


if __name__ == "__main__":
    unittest.main()
