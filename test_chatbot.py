"""Basic tests for the rulebook RAG chatbot."""

import unittest
from pathlib import Path

from chatbot import RulebookChatbot, chunk_text, default_pdf, load_pdf_chunks

WORKDIR = Path(__file__).resolve().parent


class TestRulebookChatbot(unittest.TestCase):
    def test_chunk_text_overlap_and_validation(self):
        text = "word " * 400
        chunks = chunk_text(text.strip(), chunk_size=300, overlap=50)
        self.assertGreater(len(chunks), 3)
        self.assertTrue(all(0 < len(c) <= 300 for c in chunks))
        with self.assertRaises(ValueError):
            chunk_text("abc", chunk_size=100, overlap=100)

    def test_load_pdf_chunks(self):
        pdf = default_pdf(WORKDIR)
        chunks = load_pdf_chunks(pdf)
        self.assertGreater(len(chunks), 40)
        self.assertEqual(chunks[0]["page"], 1)
        self.assertIn("Human Capital", chunks[0]["text"])

    def test_rag_end_to_end_and_cache(self):
        pdf = default_pdf(WORKDIR)
        bot = RulebookChatbot(pdf)
        count = bot.collection.count()
        self.assertGreater(count, 40)

        answer, pages = bot.ask("What is the probation period and how is 'Employee' defined?")
        self.assertTrue(answer)
        self.assertIn(4, pages)
        self.assertIn("3 to 6", answer)

        # Follow-up turn uses conversation context.
        followup, _ = bot.ask("Does that definition cover contract employees?")
        self.assertIn("not", followup.lower())

        # Re-opening reuses the persisted Chroma collection without re-indexing.
        bot2 = RulebookChatbot(pdf)
        self.assertEqual(bot2.collection.count(), count)


if __name__ == "__main__":
    unittest.main()
