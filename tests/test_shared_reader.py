import unittest

from benchmarks.shared_reader import ReaderProtocol, read_pair


class SharedReaderTests(unittest.TestCase):
    def setUp(self):
        self.seen = []

        def generate(prompt):
            self.seen.append(prompt)
            return "answer"

        self.reader = ReaderProtocol(
            render=lambda q, ev: "<" + q + "|" + "|".join(ev) + ">",
            count_tokens=len,
            generate=generate,
        )

    def test_one_reader_one_exact_budget_no_cross_contamination(self):
        c, b = read_pair(self.reader, question="Q",
                         candidate=("long passage", "one", "z", "extra"),
                         baseline=("cat", "y"),
                         prompt_token_budget=9)
        self.assertEqual(self.seen, ["<Q|one|z>", "<Q|cat|y>"])
        self.assertEqual((c.prompt_tokens, b.prompt_tokens), (9, 9))
        self.assertEqual(c.evidence_indices, (1, 2))
        self.assertEqual(b.evidence_indices, (0, 1))

    def test_empty_evidence_has_same_framing(self):
        c, b = read_pair(self.reader, question="Q", candidate=(),
                         baseline=("    ", "toolong"), prompt_token_budget=4)
        self.assertEqual(self.seen, ["<Q|>", "<Q|>"])
        self.assertEqual(c, b)

    def test_overhead_and_malformed_second_side_fail_before_generation(self):
        with self.assertRaises(ValueError):
            read_pair(self.reader, question="Q", candidate=(), baseline=(),
                      prompt_token_budget=3)
        with self.assertRaises(TypeError):
            read_pair(self.reader, question="Q", candidate=("ok",),
                      baseline=("ok", 1), prompt_token_budget=10)
        self.assertFalse(self.seen)

    def test_invalid_token_count_fails_closed(self):
        broken = ReaderProtocol(self.reader.render, lambda _: True, self.reader.generate)
        with self.assertRaises(ValueError):
            read_pair(broken, question="Q", candidate=(), baseline=(),
                      prompt_token_budget=100)
        self.assertFalse(self.seen)

