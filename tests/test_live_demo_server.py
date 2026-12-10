import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'eval'))
import live_demo_server as live  # noqa: E402

ROOT = ['n : ℕ\n⊢ n + 0 = n']
MID = ['n : ℕ\n⊢ n = n']


def run(steps):
    marker = live.LoopMarker()
    marker(dict(event='attempt_start', goals=ROOT, sample=0))
    return [marker(dict(event='step', step=i, **s)) for i, s in enumerate(steps)]


class LoopMarkerTest(unittest.TestCase):
    def test_clean_attempt_has_no_markers(self):
        out = run([dict(action='simp only [add_zero]', status='changed', goals=MID, accepted=False),
                   dict(action='rfl', status='accepted', goals=[], accepted=True)])
        self.assertEqual([(e['repeat'], e['revisit'], e['stall']) for e in out], [(False, False, False)] * 2)
        self.assertEqual(out[1]['post'], 'qed')

    def test_repeat_of_rejected_action_at_same_state(self):
        bad = dict(action='```lean\nexact foo\n```', status='rejected', goals=ROOT, accepted=False, error='unknown')
        out = run([bad, dict(bad, action='exact   foo'), dict(bad, action='exact bar')])
        self.assertEqual([e['repeat'] for e in out], [False, True, False])
        self.assertEqual(out[0]['post'], out[0]['pre'])

    def test_revisit_after_backtrack_and_renamed_state_counts_as_same(self):
        renamed = ['m : ℕ\n⊢ m + 0 = m']
        out = run([dict(action='simp only [add_zero]', status='changed', goals=MID, accepted=False),
                   dict(action='bad', status='rejected', goals=renamed, accepted=False, harness_backtrack=True)])
        self.assertTrue(out[1]['revisit'])
        self.assertEqual(out[1]['post'], out[0]['pre'])

    def test_stall_after_three_unchanged_steps(self):
        out = run([dict(action=f'try{i}', status='rejected', goals=ROOT, accepted=False) for i in range(4)])
        self.assertEqual([e['stall'] for e in out], [False, False, True, True])
        self.assertEqual(out[-1]['stall_run'], 4)


class SearchTest(unittest.TestCase):
    def test_ranks_by_word_hits_and_skips_misses(self):
        qs = [dict(name='a', informal='odd square is odd', header='theorem a'),
              dict(name='b', informal='gcd divides', header='theorem b'),
              dict(name='c', informal='odd sum', header='theorem c')]
        self.assertEqual([q['name'] for q in live.search(qs, 'odd square', 10)], ['a', 'c'])
        self.assertEqual(live.search(qs, 'prime', 10), [])


class CustomProblemTest(unittest.TestCase):
    def test_accepts_one_statement_with_or_without_sorry(self):
        for text in ('theorem my_q (n : ℕ) : n + 0 = n', 'theorem my_q (n : ℕ) : n + 0 = n := by sorry',
                     '  theorem my_q (n : ℕ) : n + 0 = n := by  '):
            p = live.custom_problem(dict(lean=text, informal=' adding zero '))
            self.assertEqual((p['name'], p['header'], p['informal']), ('my_q', 'theorem my_q (n : ℕ) : n + 0 = n', 'adding zero'))
        self.assertEqual(live.custom_problem(dict(lean='theorem t : True'))['informal'], '(your own statement)')

    def test_rejects_non_theorems_two_statements_and_inner_sorry(self):
        for text in ('', 'lemma t : True', 'example : True', 'theorem a : True\n\ntheorem b : True',
                     'theorem t : True := by\n  sorry\n  exact trivial'):
            with self.assertRaises(ValueError, msg=text):
                live.custom_problem(dict(lean=text))


class PresetTest(unittest.TestCase):
    def test_bank_presets_resolve_and_new_question_joins_search(self):
        import json
        import tempfile
        qs = [dict(bank='heldout', name='ho_a', informal='odd square', header='theorem ho_a')]
        spec = dict(presets=[dict(level='easy', name='ho_a', recorded={'W': [1, 2]}),
                             dict(level='new', name='new_b', informal='fresh', header='theorem new_b')])
        with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as handle:
            json.dump(spec, handle)
        presets = live.load_presets(handle.name, qs)
        self.assertEqual([(p['level'], p['name']) for p in presets], [('easy', 'ho_a'), ('new', 'new_b')])
        self.assertEqual([q['name'] for q in live.search(qs, 'fresh', 5)], ['new_b'])
        spec['presets'].append(dict(level='hard', name='missing'))
        Path(handle.name).write_text(json.dumps(spec))
        with self.assertRaises(SystemExit):
            live.load_presets(handle.name, qs)


if __name__ == '__main__':
    unittest.main()
