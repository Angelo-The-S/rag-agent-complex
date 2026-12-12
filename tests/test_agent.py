import math
import unittest

from rag_agent_complex.api import (
    EscaladeTool,
    OrderStatusTool,
    SearchTool,
    UserProfileTool,
    build_index,
    load_documents,
    run_agent,
)
from rag_agent_complex.api.fastapi_app import resolve_data_path


def build_tools(index):
    return {
        "search": SearchTool(index),
        "order": OrderStatusTool(),
        "profile": UserProfileTool(),
        "escalade": EscaladeTool(),
    }


class AgentTests(unittest.TestCase):
    def test_project_data_paths_are_independent_of_working_directory(self):
        self.assertEqual(resolve_data_path("data/documents"), resolve_data_path("./data/documents"))
        self.assertEqual(len(load_documents("data/documents")), 2)

    def test_index_idf_counts_documents_not_repeated_terms(self):
        index = build_index([
            {"text": "rare rare rare common", "source": "one.md"},
            {"text": "common", "source": "two.md"},
        ])

        self.assertGreater(index["idf"]["rare"], index["idf"]["common"])
        self.assertAlmostEqual(index["idf"]["rare"], 1 + math.log(3 / 2))

    def test_order_question_uses_requested_order_and_cites_tool(self):
        index = build_index([
            {"text": "Les commandes sont traitées selon leur statut.", "source": "orders.md"}
        ])

        response = run_agent(
            "Quel est le statut de la commande CMD-002 ?",
            index,
            build_tools(index),
        )

        self.assertIn("livree", response.reponse)
        self.assertNotIn("en_cours", response.reponse)
        self.assertEqual(response.source, "outil_commande")
        self.assertEqual(response.categorie, "logistique")
        self.assertEqual(len(response.historique), 4)

    def test_document_answer_includes_matching_evidence_and_source(self):
        index = build_index([
            {
                "text": "La demande de remboursement doit être soumise dans les 30 jours.",
                "source": "procedures.md",
            },
            {"text": "Le contrat prévoit 25 jours de congé payé.", "source": "contrats.md"},
        ])

        response = run_agent(
            "Quel est le délai pour soumettre une demande de remboursement ?",
            index,
            build_tools(index),
        )

        self.assertIn("30 jours", response.reponse)
        self.assertEqual(response.source, "procedures.md")
        self.assertEqual(response.categorie, "financier")
        self.assertFalse(response.necessite_humain)

    def test_document_answer_returns_a_concise_passage_and_real_confidence(self):
        index = build_index([{"text": "Les employés peuvent demander un remboursement. La demande doit être soumise dans les 30 jours suivant les frais. Les repas seuls ne sont pas remboursables.", "source": "procedures.md"}])
        response = run_agent("Quel est le délai pour soumettre une demande de remboursement ?", index, build_tools(index))

        self.assertIn("30 jours", response.reponse)
        self.assertLess(len(response.reponse), 400)
        expected_score = SearchTool(index).search("Quel est le délai pour soumettre une demande de remboursement ?", top_k=1)[0]["score"]
        self.assertAlmostEqual(response.confiance, expected_score)

    def test_unsupported_question_is_escalated(self):
        index = build_index([
            {"text": "Les congés payés sont de 25 jours.", "source": "contrats.md"}
        ])

        response = run_agent(
            "Quel est le code couleur des bureaux ?",
            index,
            build_tools(index),
        )

        self.assertTrue(response.necessite_humain)
        self.assertIn("Validation humaine requise", response.reponse)
        self.assertEqual(len(response.historique), 4)


if __name__ == "__main__":
    unittest.main()
