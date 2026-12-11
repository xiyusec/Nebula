import unittest

from intentcompiler.redact import redact_text


class RedactTest(unittest.TestCase):
    def test_redacts_email_phone_and_id(self):
        text = "邮箱 a.b+c@example.com，电话 13800138000，身份证 110101199001011234"
        redacted, items = redact_text(text)
        self.assertNotIn("a.b+c@example.com", redacted)
        self.assertNotIn("13800138000", redacted)
        self.assertNotIn("110101199001011234", redacted)
        self.assertGreaterEqual(len(items), 3)

    def test_keeps_normal_numbers(self):
        text = "HR 1.20，95% CI 1.08-1.33，2024 年"
        redacted, items = redact_text(text)
        self.assertEqual(text, redacted)
        self.assertEqual(items, [])


if __name__ == "__main__":
    unittest.main()
