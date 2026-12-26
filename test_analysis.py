"""Проверки очистки, границ диапазонов и согласованности агрегации."""
import unittest

import pandas as pd

from analysis import clean, generate, summarize


class AnalysisTest(unittest.TestCase):
    def test_clean(self):
        data, rejected = clean(generate())
        self.assertEqual(len(data), 669)
        self.assertEqual(rejected.index.tolist(), [2, 3, 4, 672])
        self.assertFalse(data.duplicated(["day", "hour"]).any())

    def test_limits(self):
        sample = pd.DataFrame([[1, 7, 0, 1], [1, 8, 5, 2],
                               [1, 19, 6, 3], [1, 20, -1, 4]],
                              columns=["day", "hour", "temp", "kwh"])
        data, _, _, bands, _ = summarize(sample)
        self.assertEqual(data["shift"].tolist(), ["Ночь", "День", "День", "Ночь"])
        self.assertEqual(bands["sum"].tolist(), [5, 2, 3])

    def test_totals(self):
        data, _ = clean(generate())
        _, stats, weekly, bands, daily = summarize(data)
        for total in (weekly["sum"].sum(), bands["sum"].sum(),
                      daily.total_kwh.sum()):
            self.assertAlmostEqual(total, stats.loc["sum", "kwh"])
        self.assertEqual(daily.complete.sum(), 27)
        self.assertEqual(daily.loc[1, "hours"], 21)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            clean(generate().iloc[[2]])


if __name__ == "__main__":
    unittest.main()
