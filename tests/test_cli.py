import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from rag_agent_complex.api import ReponseAgent
from rag_agent_complex import cli


class CliTests(unittest.TestCase):
    def test_evaluate_loads_questions_file_and_checks_citation(self):
        dataset = {
            "questions": [{
                "question": "Quel est le délai de remboursement ?",
                "expected_answer": "30 jours",
                "expected_source": "procedures.md",
            }]
        }
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False) as questions_file:
            json.dump(dataset, questions_file)
            path = questions_file.name

        response = ReponseAgent(
            reponse="La demande est à soumettre sous 30 jours.",
            source="procedures.md",
            confiance=0.9,
            categorie="financier",
            etape_actuelle=4,
            total_etapes=5,
        )
        output = io.StringIO()
        try:
            with patch.object(cli, "load_documents", return_value=[
                {"text": "La demande doit être soumise sous 30 jours.", "source": "procedures.md"}
            ]), patch.object(cli, "run_agent", return_value=response):
                with contextlib.redirect_stdout(output):
                    result = cli.cmd_evaluate(path)
        finally:
            os.unlink(path)

        self.assertEqual(result, 0)
        self.assertIn("Réponses contenant le résultat attendu: 1.0000 (1/1)", output.getvalue())
        self.assertIn("Couverture des citations: 1.0000 (1/1)", output.getvalue())


if __name__ == "__main__":
    unittest.main()
