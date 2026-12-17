import sys
from pathlib import Path
import unittest
import copy
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from extent_reference_validation import compare_annotated_extents


class ExtentValidationTests(unittest.TestCase):
    def proposal(self,points,name='auto'):
        return dict(segment_id=name,status='review',full_points=np.asarray(points,float).tolist())

    def test_longer_automatic_path_recovers_whole_reference_without_generation_input(self):
        ref=[dict(reference_id=7,points=[[20,0],[80,0]])]
        paths=[self.proposal([[0,0],[100,0]])];before=copy.deepcopy(paths)
        rows,summary=compare_annotated_extents(ref,paths)
        self.assertEqual(summary['n_geometrically_covered_extents'],1)
        self.assertEqual(rows[0]['status'],'matched')
        self.assertAlmostEqual(rows[0]['source_span_fraction'],.6)
        self.assertEqual(paths,before)

    def test_fragments_cannot_be_unioned_into_a_complete_path(self):
        refs=[dict(reference_id=1,points=[[0,0],[100,0]])]
        paths=[self.proposal([[0,0],[50,0]],'a'),self.proposal([[50,0],[100,0]],'b')]
        rows,s=compare_annotated_extents(refs,paths)
        self.assertEqual(s['n_geometrically_covered_extents'],0)
        self.assertIsNone(rows[0]['waviness_error'])

    def test_wrong_shortcut_cannot_recover_curved_extent(self):
        x=np.linspace(0,100,101);y=25*np.sin(np.pi*x/100)
        rows,s=compare_annotated_extents([dict(reference_id=1,points=np.c_[x,y])],[self.proposal([[0,0],[100,0]])])
        self.assertEqual(s['n_geometrically_covered_extents'],0)

    def test_duplicate_equivalent_paths_are_one_shape_group(self):
        refs=[dict(reference_id=1,points=[[20,0],[80,0]])]
        rows,s=compare_annotated_extents(refs,[self.proposal([[0,0],[100,0]],'a'),self.proposal([[-10,0],[120,0]],'b')])
        self.assertEqual(rows[0]['status'],'matched')
        self.assertEqual(rows[0]['n_distinct_span_groups'],1)
        self.assertEqual(len(rows[0]['equivalent_source_ids']),2)

    def test_one_source_may_cover_two_selected_extents_without_claiming_two_fibers(self):
        refs=[dict(reference_id=1,points=[[10,0],[60,0]]),dict(reference_id=2,points=[[70,0],[120,0]])]
        rows,s=compare_annotated_extents(refs,[self.proposal([[0,0],[130,0]])])
        self.assertEqual(s['n_geometrically_covered_extents'],2)
        self.assertEqual(s['n_unique_source_paths'],1)

    def test_ambiguous_revisited_endpoint_is_not_oracle_selected(self):
        refs=[dict(reference_id=1,points=[[0,0],[80,0]])]
        path=[[0,0],[100,0],[100,30],[0,30],[0,0],[100,0]]
        rows,s=compare_annotated_extents(refs,[self.proposal(path)])
        self.assertEqual(s['n_geometrically_covered_extents'],0)
        self.assertEqual(rows[0]['endpoint_projection_ambiguities'],['auto'])

    def test_reversed_source_is_valid_and_rejected_source_excluded(self):
        ref=[dict(reference_id=1,points=[[20,0],[80,0]])]
        rows,s=compare_annotated_extents(ref,[self.proposal([[100,0],[0,0]])])
        self.assertEqual(rows[0]['status'],'matched')
        rejected=self.proposal([[0,0],[100,0]]);rejected['status']='rejected'
        rows,s=compare_annotated_extents(ref,[rejected])
        self.assertEqual(s['n_nonrejected_proposals'],0)

    def test_dense_small_repeated_endpoint_visits_are_ambiguous(self):
        theta=np.linspace(np.pi,3*np.pi,101)
        circle=np.c_[.3+.3*np.cos(theta),.3*np.sin(theta)]
        path=np.vstack([[[-50,0],[0,0]],*[circle for _ in range(15)],[[500,0],[550,0]]])
        refs=[dict(reference_id=1,points=[[0,0],[500,0]])]
        rows,s=compare_annotated_extents(refs,[self.proposal(path)])
        self.assertEqual(s['n_geometrically_covered_extents'],0)
        self.assertEqual(rows[0]['endpoint_projection_ambiguities'],['auto'])
        self.assertIsNone(rows[0]['waviness_error'])


if __name__=='__main__':unittest.main()
