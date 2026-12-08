import json
import unittest
from unittest.mock import patch

import app


class FakeEmbeddings:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    @staticmethod
    def _vector(text: str) -> list[float]:
        text = text.lower()
        if any(term in text for term in ("car", "automobile", "sedan")):
            return [1.0, 0.0]
        return [0.0, 1.0]


class FakeModel:
    def __init__(self, response: dict[str, object]) -> None:
        self.response = response

    def chat(self, **_: object) -> dict[str, object]:
        return {
            "choices": [
                {"message": {"content": json.dumps(self.response)}}
            ]
        }


class HybridRetrievalTests(unittest.TestCase):
    def test_hybrid_retriever_returns_keyword_and_semantic_scores(self) -> None:
        chunks = [
            {"text": "car automobile", "source": "cars.pdf", "page": 1},
            {"text": "engine motor", "source": "engines.pdf", "page": 2},
        ]
        retriever = app.HybridRetriever(chunks, FakeEmbeddings())

        results = retriever.retrieve("car", top_k=1)

        self.assertEqual(results[0]["source"], "cars.pdf")
        self.assertGreater(results[0]["keyword_score"], 0)
        self.assertGreater(results[0]["semantic_score"], 0)

    def test_empty_corpus_returns_not_found_without_model_access(self) -> None:
        retriever = app.HybridRetriever([], FakeEmbeddings())
        self.assertEqual(
            app.answer_query("A question", [], retriever=retriever),
            app.NOT_FOUND,
        )

    def test_answer_prompt_contains_retrieved_page_citation(self) -> None:
        chunks = [
            {
                "text": "Course files document assessment outcomes.",
                "source": "guide.pdf",
                "page": 4,
            }
        ]
        retriever = app.HybridRetriever(chunks, FakeEmbeddings())

        class CapturingModel:
            messages: list[dict[str, str]]
            params: dict[str, int]

            def chat(
                self, *, messages: list[dict[str, str]], params: dict[str, int]
            ) -> dict[str, object]:
                self.messages = messages
                self.params = params
                return {
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    "Course files document assessment outcomes "
                                    "[guide.pdf, Page 4]."
                                )
                            }
                        }
                    ]
                }

        model = CapturingModel()
        with patch.object(app, "_get_model", return_value=model):
            answer = app.answer_query(
                "assessment outcomes",
                chunks,
                retriever=retriever,
            )

        self.assertIn("[guide.pdf, Page 4]", model.messages[1]["content"])
        self.assertEqual(model.params["max_tokens"], 650)
        self.assertIn("[guide.pdf, Page 4]", answer)


class MappingAuditTests(unittest.TestCase):
    def test_copo_generator_fills_omitted_pairs_as_unmapped(self) -> None:
        response = {
            "course_outcomes": [
                {"id": "CO1", "action_verb": "apply", "blooms_level": "Apply"}
            ],
            "mappings": [
                {
                    "course_outcome_id": "CO1",
                    "program_outcome_id": "PO1",
                    "strength": 1,
                    "blooms_level": "Apply",
                    "justification": "Applies the stated knowledge.",
                    "citations": [],
                }
            ],
        }
        with patch.object(app, "_get_model", return_value=FakeModel(response)):
            report = app.generate_and_audit_copo_matrix(
                "Sample course",
                "CO1 | Apply knowledge",
                "PO1 | Engineering knowledge\nPO2 | Communication",
                [],
            )

        self.assertEqual(len(report["mappings"]), 2)
        self.assertIsNone(report["mappings"][1]["strength"])
        self.assertEqual(report["matrix"][0]["PO2"], "-")
        self.assertIn(
            "unmapped_program_outcome",
            {flag["code"] for flag in report["flags"]},
        )

    def test_matrix_has_every_pair_and_flags_assessor_risks(self) -> None:
        course_outcomes = [
            {"id": "CO1", "description": "Analyze systems", "blooms_level": "Apply"},
            {"id": "CO2", "description": "Explain concepts", "blooms_level": "Understand"},
        ]
        program_outcomes = [
            {"id": "PO1", "description": "Engineering knowledge", "blooms_level": None},
            {"id": "PSO1", "description": "Software development", "blooms_level": None},
        ]
        response = {
            "mappings": [
                {
                    "course_outcome_id": "CO1",
                    "program_outcome_id": "PO1",
                    "strength": 3,
                    "blooms_level": "Apply",
                    "justification": "Directly applies engineering knowledge.",
                    "citations": [],
                },
                {
                    "course_outcome_id": "CO1",
                    "program_outcome_id": "PSO1",
                    "strength": 3,
                    "blooms_level": "Create",
                    "justification": "Applies the outcome to software design.",
                    "citations": [],
                },
                {
                    "course_outcome_id": "CO2",
                    "program_outcome_id": "PO1",
                    "strength": None,
                    "blooms_level": "Understand",
                    "justification": "No defensible contribution.",
                    "citations": [],
                },
                {
                    "course_outcome_id": "CO2",
                    "program_outcome_id": "PSO1",
                    "strength": None,
                    "blooms_level": "Understand",
                    "justification": "No defensible contribution.",
                    "citations": [],
                },
            ]
        }
        with patch.object(app, "_get_model", return_value=FakeModel(response)):
            report = app.generate_mapping_matrix(
                course_outcomes, program_outcomes
            )

        self.assertEqual(len(report["matrix"]), 2)
        self.assertEqual(report["matrix"][0]["PSO1"], 3)
        flag_codes = {flag["code"] for flag in report["flags"]}
        self.assertIn("all_3_inflation", flag_codes)
        self.assertIn("blooms_mismatch", flag_codes)
        self.assertIn("unmapped_course_outcome", flag_codes)
        unmapped_program_flags = app.audit_mapping_matrix(
            [course_outcomes[0]],
            [{"id": "PO2", "description": "Unrepresented outcome"}],
            [
                {
                    "course_outcome_id": "CO1",
                    "program_outcome_id": "PO2",
                    "strength": None,
                    "blooms_level": None,
                    "justification": "No contribution.",
                    "citations": [],
                }
            ],
        )
        self.assertIn(
            "unmapped_program_outcome",
            {flag["code"] for flag in unmapped_program_flags},
        )
        self.assertIn("CO1", app.mapping_matrix_csv(report))
        self.assertIn("Assessor red flags", app.mapping_matrix_markdown(report))

    def test_outcome_parser_requires_bloom_levels_for_course_outcomes(self) -> None:
        with self.assertRaises(ValueError):
            app.parse_outcome_definitions(
                "CO1 | Apply knowledge", include_blooms=True
            )


class CriterionAuditTests(unittest.TestCase):
    def test_readiness_audit_validates_source_citations(self) -> None:
        chunks = [
            {
                "text": "Course files document outcomes and assessment.",
                "source": "guide.pdf",
                "page": 2,
            }
        ]
        retriever = app.HybridRetriever(chunks, FakeEmbeddings())
        response = {
            "readiness_score": 65,
            "verified_items": [
                {
                    "item": "Course files are available.",
                    "citations": ["[guide.pdf, Page 2]"],
                }
            ],
            "missing_items": [
                {"item": "No attainment summary listed.", "citations": []}
            ],
            "weak_items": [],
            "corrective_actions": ["Prepare an attainment summary."],
        }
        with patch.object(app, "_get_model", return_value=FakeModel(response)):
            report = app.audit_criterion_readiness(
                "Criterion 3",
                "Course files",
                retriever=retriever,
            )

        self.assertEqual(report["readiness_score"], 65)
        self.assertEqual(
            report["verified_items"][0]["citations"],
            ["[guide.pdf, Page 2]"],
        )
        self.assertIn("Readiness score", app.criterion_audit_markdown(report))

        response["verified_items"][0]["citations"] = [
            "[guide.pdf, Page 2]",
            "[fabricated.pdf, Page 9]",
        ]
        with patch.object(app, "_get_model", return_value=FakeModel(response)):
            report = app.audit_criterion_readiness(
                "Criterion 3",
                "Course files",
                retriever=retriever,
            )

        self.assertEqual(
            report["verified_items"][0]["citations"],
            ["[guide.pdf, Page 2]"],
        )
        self.assertNotIn("[fabricated.pdf, Page 9]", str(report))

        response["verified_items"][0]["citations"] = ["[fabricated.pdf, Page 9]"]
        with patch.object(app, "_get_model", return_value=FakeModel(response)):
            report = app.audit_criterion_readiness(
                "Criterion 3",
                "Course files",
                retriever=retriever,
            )

        self.assertEqual(report["verified_items"], [])
        self.assertIn(
            "Course files are available.",
            {item["item"] for item in report["missing_items"]},
        )
        self.assertNotIn("[fabricated.pdf, Page 9]", str(report))


if __name__ == "__main__":
    unittest.main()
