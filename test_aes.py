import unittest

from aes import aes_encrypt_block


class AESTest(unittest.TestCase):
    def test_aes_128_known_vector(self):
        plaintext = bytes.fromhex("00112233445566778899aabbccddeeff")
        key = bytes.fromhex("000102030405060708090a0b0c0d0e0f")
        expected = bytes.fromhex("69c4e0d86a7b0430d8cdb78070b4c55a")

        self.assertEqual(aes_encrypt_block(plaintext, key), expected)


if __name__ == "__main__":
    unittest.main()
