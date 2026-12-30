"""Run with python -m unittest discover -s tests -v."""
import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from thermotrace import ROOT, WIDTH, HEIGHT
from thermotrace.capture import capture
from thermotrace.audit import audit, episodes
from thermotrace.__main__ import read_capture, write_capture
from thermotrace.data import recordings
from thermotrace.model import check_frames, features, forecast, samples, states, weights


class TestThermoTrace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.i7 = recordings()
        cls.i5 = recordings('i5')
        cls.nets = weights()

    def test_corpus_and_labels(self):
        self.assertEqual((len(self.i7), len(self.i5)), (19, 5))
        self.assertEqual(set(self.nets), set(self.i7) | {'all'})
        for frames, ref in [*self.i7.values(), *self.i5.values()]:
            self.assertEqual(frames.shape, (100, HEIGHT, WIDTH))
            self.assertEqual(ref.shape, (100,))
            self.assertTrue(np.all(frames.max((1, 2)) <= ref + 0.051))
            self.assertEqual(samples(frames, ref)[0].shape, (88, 7))

    def test_never_reads_the_future(self):
        frames, ref = self.i7["encode-flac"]
        other = frames.copy()
        other[48:] += 50
        net = self.nets['encode-flac']
        self.assertEqual(list(states(frames, 90, net))[:48],
                         list(states(other, 90, net))[:48])
        x, y = samples(frames, ref)
        self.assertAlmostEqual(float(y[47-6]), float(max(ref[48:54])))
        np.testing.assert_array_equal(x[0], features(frames[:7]))

    def test_reported_crossing(self):
        frames, ref = self.i7['encode-flac']
        rows = list(states(frames, 90, self.nets['encode-flac']))
        self.assertEqual(rows[47]['status'], 'forecast')
        self.assertEqual(rows[47]['peak_c'], 89.4)
        self.assertEqual((rows[47]['x'], rows[47]['y']), (28, 22))
        self.assertLess(ref[47], 90)
        self.assertEqual(np.where(ref >= 90)[0][0], 49)
        self.assertEqual(rows[49]['status'], 'limit')

    def test_warmup_and_limit_priority(self):
        a = np.full((10, HEIGHT, WIDTH), 50.)
        rows = list(states(a, 90, self.nets['all']))
        self.assertTrue(all(r['forecast_c'] is None for r in rows[:6]))
        self.assertIsNotNone(rows[6]['forecast_c'])
        self.assertEqual(next(states(a, 50, self.nets['all']))['status'], "limit")
        self.assertTrue(all(r['forecast_c'] is None for r in states(a, 90)))

    def test_edge_hotspot_and_rise(self):
        f = np.full((7, HEIGHT, WIDTH), 35.)
        f[-1, -1, -1] = 55
        np.testing.assert_allclose(features(f), [55, 15, 20, 20, 20, 20/768, 5])

    def test_reject_bad_arrays_and_limits(self):
        for a in [np.zeros((0, 24, 32)), np.zeros((2, 32, 24)),
                  np.zeros((2, 24)), np.full((3, 24, 32), np.nan),
                  np.full((2, 24, 32), 600)]:
            with self.assertRaises(ValueError):
                check_frames(a)
        with self.assertRaises(ValueError):
            next(states(self.i7['idle'][0], np.nan))

    def test_csv_roundtrip_and_bad_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"demo.csv"
            frames = self.i5['flac'][0][:6]
            write_capture(p, np.arange(6)/60, frames)
            t, copy = read_capture(p)
            np.testing.assert_allclose(t, np.arange(6)/60, atol=1e-8)
            np.testing.assert_array_equal(frames, copy)
            with self.assertRaises(FileExistsError):
                write_capture(p, t, frames)
            bad = Path(tmp)/"invalid.csv"
            write_capture(bad, [0]*6, frames)
            with self.assertRaises(ValueError):
                read_capture(bad)

    def test_mock_capture(self):
        class Mock:
            def getFrame(self, a):
                a[3] = 71.3
        f = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()):
            capture(Mock(), f, 2, 70, clock=iter([0., .4, .8]).__next__)
        rows = list(csv.DictReader(io.StringIO(f.getvalue())))
        self.assertEqual(len(rows), 2)
        self.assertEqual(float(rows[1]['p3']), 71.3)

    def test_bad_sensor_stops(self):
        class Bad:
            def getFrame(self, a):
                raise ValueError()
        with self.assertRaises(RuntimeError):
            capture(Bad(), io.StringIO(), 1, 90)

    def test_upcoming_only(self):
        stats = audit("i7")
        self.assertEqual([stats[k] for k in ("eligible", "positive", "mlp_tp", "mlp_fp")],
                         [1045, 40, 18, 2])
        self.assertEqual(audit("i5")['positive'], 0)

    def test_lead_in_frames(self):
        rows = list(episodes("i7"))
        self.assertEqual([(w, t, r['mlp'], r['linear']) for w, t, r in rows],
                         [('cachebench', 68, 2, 6), ('encode-flac', 49, 2, 6),
                          ('t-test1', 21, 1, 1), ('t-test1', 79, 1, 1)])
        self.assertIsNone(rows[2][2]['offset'])
        self.assertFalse(list(episodes("i5")))

    def test_both_reports_match_shipped_weights(self):
        for cpu, recordings_ in [('i7', self.i7), ('i5', self.i5)]:
            report = json.loads((ROOT / f'docs/{cpu}_metrics.json').read_text())
            y_all, p_all = [], []
            for name, pair in recordings_.items():
                x, y = samples(*pair)
                key = name if cpu == "i7" else 'all'
                pred = forecast(x, self.nets[key])
                self.assertTrue(np.all(pred >= x[:, 0]))
                y_all.extend(y)
                p_all.extend(pred)
            y, p = np.array(y_all), np.array(p_all)
            ref = report['metrics']['pooled']['mlp']
            self.assertEqual(len(y), report['windows'])
            self.assertAlmostEqual(abs(y-p).mean(), ref['mae'], places=5)
            self.assertEqual(((y>=90)&(p<90)).sum(), ref['fn'])
            self.assertEqual(((y<90)&(p>=90)).sum(), ref['fp'])


if __name__ == "__main__":
    unittest.main()
