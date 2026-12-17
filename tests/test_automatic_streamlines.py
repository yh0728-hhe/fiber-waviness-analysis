"""Image-only automatic seed/continuation checks on constructed geometry."""
import copy
import json
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from automatic_streamlines import (trace_automatic_streamlines, _deduplicate, _select_seeds,
                                    AUTOMATIC_STREAMLINE_PARAMETERS)


def render(points, shape=(192, 192)):
    image = np.zeros(shape)
    pixels = np.rint(points).astype(int)
    image[pixels[:, 1], pixels[:, 0]] = 200
    return gaussian_filter(image, 2)


def fragment(points, name='image_fragment'):
    return dict(segment_id=name, status='review', full_points=np.asarray(points).tolist())


class AutomaticStreamlineTests(unittest.TestCase):
    def test_fully_automatic_seed_generation_and_straight_continuation(self):
        xy = np.c_[np.arange(20, 171), np.full(151, 96)]
        paths, diagnostic = trace_automatic_streamlines(render(xy))
        self.assertGreater(len(paths), 0)
        longest = max(paths, key=lambda p: p['raw_contour_length_px'])
        self.assertLess(float(np.max(abs(np.asarray(longest['full_points'])[:, 1]-96))), 3)
        self.assertLess(abs(longest['waviness']-1), .01)
        self.assertFalse(diagnostic['uses_manual_reference'])
        self.assertFalse(diagnostic['uses_supplied_endpoints'])
        self.assertEqual(diagnostic['seed_source'], 'automatic_analyze_array')
        self.assertEqual(longest['status'], 'review')
        json.dumps([paths, diagnostic], allow_nan=False)

    def test_curved_continuation_extends_both_sides_of_an_automatic_fragment(self):
        t = np.linspace(0, np.pi/2, 400)
        xy = np.c_[30+90*np.cos(t), 30+90*np.sin(t)]
        source = fragment(xy[130:270])
        paths, diagnostic = trace_automatic_streamlines(render(xy), [source])
        self.assertEqual(diagnostic['n_seeds'], 1)
        self.assertEqual(len(paths), 1)
        path = paths[0]
        self.assertGreater(path['raw_contour_length_px'], 100)
        radii = np.linalg.norm(np.asarray(path['full_points'])-[30, 30], axis=1)
        self.assertLess(float(np.quantile(abs(radii-90), .95)), 5)
        self.assertGreater(path['waviness'], 1.05)
        self.assertEqual(path['source_segment_ids'], ['image_fragment'])

    def test_low_coherence_crossing_keeps_incoming_horizontal_heading(self):
        xy = np.r_[np.c_[np.arange(20, 171), np.full(151, 96)],
                   np.c_[np.full(151, 96), np.arange(20, 171)]]
        seed = fragment(np.c_[np.arange(60, 111), np.full(51, 96)])
        paths, _ = trace_automatic_streamlines(render(xy), [seed])
        self.assertEqual(len(paths), 1)
        self.assertLess(float(np.max(abs(np.asarray(paths[0]['full_points'])[:, 1]-96))), 3)
        self.assertTrue(paths[0]['tracing_diagnostics']['low_coherence_supported_steps'] > 0)

    def test_blank_image_and_long_blank_gap_do_not_create_a_cross_gap_fiber(self):
        paths, diagnostic = trace_automatic_streamlines(np.zeros((100, 100)))
        self.assertEqual(paths, [])
        self.assertEqual(diagnostic['status'], 'weak_signal')
        xy = np.r_[np.c_[np.arange(20, 66), np.full(46, 96)],
                   np.c_[np.arange(125, 171), np.full(46, 96)]]
        seed = fragment(np.c_[np.arange(20, 66), np.full(46, 96)])
        paths, diagnostic = trace_automatic_streamlines(render(xy), [seed])
        self.assertTrue(paths)
        self.assertTrue(all(np.asarray(path['raw_points'])[:, 0].max() < 125 for path in paths))
        self.assertTrue(any('weak_gap' in p['tracing_diagnostics']['stop_reasons']
                            or 'loop' in p['tracing_diagnostics']['stop_reasons'] for p in paths))
        json.dumps([paths, diagnostic], allow_nan=False)

    def test_irrelevant_reference_like_metadata_cannot_change_seeds_or_geometry(self):
        xy = np.c_[np.arange(20, 171), np.full(151, 96)]
        raw = render(xy)
        source = fragment(np.c_[np.arange(70, 121), np.full(51, 96)])
        before = copy.deepcopy(source)
        first, _ = trace_automatic_streamlines(raw, [source])
        augmented = dict(source, treatment='CD', specimen_id='unconfirmed',
                         manual_reference_points=[[0, 0], [190, 190]],
                         desired_endpoint=[0, 0], target_length=99999)
        second, diagnostic = trace_automatic_streamlines(raw, [augmented])
        self.assertEqual(first, second)
        self.assertEqual(source, before)
        self.assertFalse(diagnostic['uses_manual_reference'])

    def test_spatial_tile_selection_and_seed_cap_are_image_only(self):
        p = dict(AUTOMATIC_STREAMLINE_PARAMETERS, maximum_seeds=2)
        model = dict(shape=(300, 300), support=np.ones((300, 300)))
        sources = [fragment(np.c_[np.arange(x, x+45), np.full(45, y)], f's{i}')
                   for i, (x, y) in enumerate([(10, 20), (12, 22), (90, 90), (160, 160)])]
        selected, diagnostic = _select_seeds(model, sources, p)
        self.assertEqual(len(selected), 2)
        self.assertEqual(len({s['tile'] for s in selected}), 2)
        self.assertEqual(diagnostic['n_spatial_tile_winners'], 3)
        self.assertEqual(diagnostic['n_seed_cap_excluded'], 1)

    def test_duplicate_reversed_routes_merge_source_ids(self):
        xy = np.c_[np.arange(20, 100, 2), np.full(40, 50)]
        def proposal(name, points):
            return dict(segment_id=name, raw_points=points.tolist(), raw_contour_length_px=78.,
                        mean_image_support=.9, source_segment_ids=[name], duplicate_seed_count=0)
        kept, count = _deduplicate([proposal('a', xy), proposal('b', xy[::-1])],
                                   AUTOMATIC_STREAMLINE_PARAMETERS)
        self.assertEqual(len(kept), 1)
        self.assertEqual(count, 1)
        self.assertEqual(kept[0]['source_segment_ids'], ['a', 'b'])

    def test_finite_route_budget_stops_a_long_supported_line(self):
        xy = np.c_[np.arange(10, 1990), np.full(1980, 40)]
        seed = fragment(np.c_[np.arange(950, 1001), np.full(51, 40)])
        paths, diagnostic = trace_automatic_streamlines(render(xy, shape=(80, 2000)), [seed])
        self.assertEqual(len(paths), 1)
        self.assertLessEqual(paths[0]['raw_contour_length_px'], 1200+1e-8)
        self.assertEqual(paths[0]['tracing_diagnostics']['stop_reasons'], ['route_budget', 'route_budget'])
        self.assertEqual(diagnostic['n_seeds'], 1)

    def test_duplicate_source_ids_and_invalid_images_fail_explicitly(self):
        xy = np.c_[np.arange(20, 171), np.full(151, 96)]
        seed = fragment(xy[50:100])
        with self.assertRaisesRegex(ValueError, 'unique'):
            trace_automatic_streamlines(render(xy), [seed, seed])
        with self.assertRaises(ValueError):
            trace_automatic_streamlines(np.full((30, 30), np.nan))


if __name__ == '__main__':
    unittest.main()
