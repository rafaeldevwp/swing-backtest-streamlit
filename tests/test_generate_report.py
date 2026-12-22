"""Testes da geração do relatório estático (dados sintéticos, sem rede)."""

import tempfile
import unittest
from pathlib import Path

import generate_report


class GenerateReportTest(unittest.TestCase):
    def test_synthetic_report_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = generate_report.main(
                [
                    "--synthetic",
                    "--tickers",
                    "PETR4.SA,AAPL",
                    "--years",
                    "3",
                    "--output-dir",
                    tmp,
                ]
            )
            self.assertEqual(code, 0)
            index = Path(tmp) / "index.html"
            csv = Path(tmp) / "results.csv"
            self.assertTrue(index.exists())
            self.assertTrue(csv.exists())
            html = index.read_text(encoding="utf-8")
            self.assertIn("Melhores indicadores por papel", html)
            self.assertIn("Dados sintéticos", html)
            self.assertIn("PETR4.SA", html)
            lines = csv.read_text(encoding="utf-8").strip().splitlines()
            # Cabeçalho + 2 papéis × 7 estratégias.
            self.assertEqual(len(lines), 1 + 2 * 7)


if __name__ == "__main__":
    unittest.main()
