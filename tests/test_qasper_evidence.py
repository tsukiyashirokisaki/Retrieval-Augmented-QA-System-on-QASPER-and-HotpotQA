import unittest

from evaluation.qasper_evidence import ParagraphCorpus, best_reference_f1, set_f1
from scripts.qasper_rescore_evidence import selection_was_parsed


def chunk(cid, text, refs, doc="paper", section="sec"):
    return {"chunk_id": cid, "doc_id": doc, "section_id": section, "text": text,
            "source_paragraphs": [{"paragraph_index": i, "paragraph_text": p} for i, p in refs]}


class ParagraphEvidenceTests(unittest.TestCase):
    def test_all_selected_paragraphs_count_not_just_gold(self):
        gold = "This is the supporting paragraph with enough text."
        other = "This paragraph does not support the answer."
        corpus = ParagraphCorpus([chunk("c", gold + "\n\n" + other, [(0, gold), (1, other)])])
        predicted, partial = corpus.project("paper", [gold + "\n\n" + other])
        reference, _ = corpus.gold_units("paper", [gold])
        self.assertEqual(partial, 0)
        self.assertEqual(len(predicted), 2)
        self.assertAlmostEqual(set_f1(predicted, reference), 2 / 3)

    def test_partial_window_cannot_credit_unseen_parent(self):
        parent = "A sufficiently long original paragraph has evidence at its far end."
        visible = "A sufficiently long original paragraph"
        corpus = ParagraphCorpus([chunk("w", visible, [(0, parent)])])
        predicted, partial = corpus.project("paper", [visible])
        reference, _ = corpus.gold_units("paper", [parent])
        self.assertEqual(partial, 1)
        self.assertEqual(set_f1(predicted, reference), 0)

    def test_unique_fragment_and_unmapped_table_are_retained(self):
        parent = "This long paragraph contains a distinct marked supporting fragment here."
        corpus = ParagraphCorpus([chunk("c", parent, [(0, parent)])])
        predicted, _ = corpus.project("paper", [parent])
        reference, counts = corpus.gold_units("paper", ["a distinct marked supporting fragment", "FLOAT SELECTED: Table 1"])
        self.assertEqual(counts, {"unique_fragment": 1, "figure_or_table": 1})
        self.assertAlmostEqual(set_f1(predicted, reference), 2 / 3)

    def test_ambiguous_fragment_cannot_choose_a_gold_match(self):
        shared = "the repeated phrase with more than twenty letters"
        a, b = "First " + shared, "Second " + shared
        corpus = ParagraphCorpus([chunk("a", a, [(0, a)]), chunk("b", b, [(1, b)])])
        reference, counts = corpus.gold_units("paper", [shared])
        predicted, _ = corpus.project("paper", [a])
        self.assertEqual(counts, {"ambiguous_fragment": 1})
        self.assertEqual(set_f1(predicted, reference), 0)

    def test_duplicate_chunk_text_with_same_paragraph_projection(self):
        paragraph = "This source paragraph appears in the abstract and the body."
        corpus = ParagraphCorpus([chunk("a", paragraph, [(0, paragraph)], section="abstract"),
                                  chunk("b", paragraph, [(0, paragraph)], section="body")])
        units, partial = corpus.project("paper", [paragraph])
        self.assertEqual(units, {("paragraph", paragraph)})
        self.assertEqual(partial, 0)

    def test_duplicate_partial_text_with_ambiguous_parents_is_rejected(self):
        text = "A repeated snippet"
        corpus = ParagraphCorpus([chunk("a", text, [(0, text + " in the first paragraph")], section="a"),
                                  chunk("b", text, [(0, text + " in the second paragraph")], section="b")])
        with self.assertRaisesRegex(ValueError, "ambiguous paragraph provenance"):
            corpus.project("paper", [text])

    def test_best_reference_and_empty_convention(self):
        self.assertEqual(best_reference_f1(set(), [set(), {("paragraph", "a")}]), 1)
        self.assertEqual(set_f1({("paragraph", "a")}, set()), 0)

    def test_selection_checks_original_parser_failure(self):
        saved = {"predicted_answer": "", "predicted_evidence": []}
        self.assertFalse(selection_was_parsed('{"predicted_answer":"No","predicted_evidence":["0"]}', saved))
        self.assertFalse(selection_was_parsed('not JSON', saved))
        saved = {"predicted_answer": "Unanswerable", "predicted_evidence": []}
        self.assertTrue(selection_was_parsed('{"predicted_answer":"Unanswerable","predicted_evidence":[]}', saved))

    def test_updated_parser_accepts_resolved_numeric_strings(self):
        saved = {"predicted_answer": "No", "predicted_evidence": ["text"], "evidence_parse_error": False}
        raw = '{"predicted_answer":"No","predicted_evidence":["0"]}'
        self.assertTrue(selection_was_parsed(raw, saved))
        saved["evidence_parse_error"] = True
        self.assertFalse(selection_was_parsed(raw, saved))


if __name__ == "__main__":
    unittest.main()
