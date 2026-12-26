"""Проверки очистки, границ диапазонов и согласованности агрегации."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from analysis import clean, generate, main, summarize


class AnalysisTest(unittest.TestCase):
    def test_clean(self):
        data, rejected = clean(generate())
        self.assertEqual(len(data), 669)
        self.assertEqual(rejected.index.tolist(), [2, 3, 4, 672])
        self.assertFalse(data.duplicated(["day", "hour"]).any())

    def test_valid_after_error(self):
        rows = [[1, 0, 5, -1], [1, 0, 5, 2], [1, 0, 5, 4]]
        sample = pd.DataFrame(rows, columns=["day", "hour", "temp", "kwh"])
        accepted, rejected = clean(sample)
        self.assertEqual(accepted.kwh.tolist(), [2])
        self.assertEqual(rejected.index.tolist(), [0, 2])

    def test_limits(self):
        sample = pd.DataFrame([[1, 7, 0, 1], [1, 8, 5, 2],
                               [1, 19, 6, 3], [1, 20, -1, 4]],
                              columns=["day", "hour", "temp", "kwh"])
        data, _, _, bands, _ = summarize(sample)
        self.assertEqual(data["shift"].tolist(),
                         ["Ночь", "День", "День", "Ночь"])
        self.assertEqual(bands["sum"].tolist(), [5, 2, 3])

    def test_totals(self):
        data, _ = clean(generate())
        _, stats, weekly, bands, daily = summarize(data)
        for total in (weekly["sum"].sum(), bands["sum"].sum(),
                      daily.total_kwh.sum()):
            self.assertAlmostEqual(total, stats.loc["sum", "kwh"])
        self.assertEqual(daily.complete.sum(), 27)
        self.assertEqual(daily.loc[1, "hours"], 21)

    def test_output_files(self):
        expected = {"clean.csv", "rejected.csv", "stats.csv", "weekly.csv",
                    "bands.csv", "daily.csv", "report.txt", "points.png",
                    "weeks.png", "bands.png", "daily.png"}
        with TemporaryDirectory() as folder:
            root = Path(folder)
            generate().to_csv(root / "dataset.csv", index=False)
            console = StringIO()
            with redirect_stdout(console):
                main(root)
            output = root / "results"
            self.assertEqual({f.name for f in output.iterdir()}, expected)
            for file in output.iterdir():
                self.assertGreater(file.stat().st_size, 0)
            report = (output / "report.txt").read_text(encoding="utf-8")
            self.assertEqual(report, console.getvalue())

    def test_incomplete_day(self):
        # Два полных дня дают -1. Третий день меняет знак связи.
        rows = [[day, hour, temp, energy]
                for day, temp, energy in [(1, 0, 2), (2, 1, 1)]
                for hour in range(24)]
        rows.extend([3, h, 10, 10] for h in range(23))
        sample = pd.DataFrame(rows, columns=["day", "hour", "temp", "kwh"])
        with TemporaryDirectory() as folder:
            root = Path(folder)
            sample.to_csv(root / "dataset.csv", index=False)
            with redirect_stdout(StringIO()) as console:
                main(root)
            self.assertIn("Полных суток: 2", console.getvalue())
            self.assertIn("Корреляция по полным суткам: -1.000",
                          console.getvalue())

    def test_invalid(self):
        with self.assertRaises(ValueError):
            clean(generate().iloc[[2]])


if __name__ == "__main__":
    unittest.main()
