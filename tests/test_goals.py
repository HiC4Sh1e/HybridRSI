import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from hybridrsi.evolution import local
from hybridrsi.goals import plan, constrain
from hybridrsi.scaffold import create_workspace, service_spec


class Goals(unittest.TestCase):
    def test_selection(self):
        profile = dict(hotspots=[dict(name="attention"), dict(name="HCCL")])
        votes = [dict(site=0), dict(site=1), dict(site=1, partner=0)]
        self.assertEqual(constrain(votes, profile, plan("只优化通信")), [votes[1]])
        self.assertEqual(constrain(votes[:1], profile, plan("优先优化通信")), votes[:1])
        self.assertEqual(constrain(votes[:1], profile, plan("只优化通信")), [])

    def test_missing_check_cannot_complete(self):
        from hybridrsi.adaptation import Adaptation
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            engine = root/"engine"
            engine.mkdir()
            (engine/"adapter.py").write_text("parallel = 16")
            check = root/"check.py"
            check.write_text("""import json
print(json.dumps(dict(tp=16, startup=True, stability=True)))
""")
            backend = Adaptation(service_spec(engine), plan("适配16卡"), check, lambda: 10)
            self.assertFalse(backend.complete)
            self.assertEqual(backend.profile()["hotspots"][0]["name"], "correctness")

    def test_adapt_then_profile(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            engine = create_workspace(root/"engine")
            adapter = engine/"adapter.py"
            original = adapter.read_bytes()
            check = root/"check.py"
            check.write_text("""import json, sys, pathlib
text = (pathlib.Path(sys.argv[1]) / 'adapter.py').read_text(encoding='utf8')
print(json.dumps(dict(tp=16 if 'parallel = 16' in text else 8,
                      startup=True, correctness=True, stability=True)))
""", encoding="utf8")
            agent = root/"agent.py"
            agent.write_text("""import difflib
from pathlib import Path
def respond(q):
    assert q['goal']['tp'] == 16
    if q['goal']['phase'] == 'optimize':
        assert 'scaling-optimization' in q['goal_skills']
        return dict(stop=True, why='finished')
    if q['action']=='analyze':
        return dict(site=0,name='tp',why='wrong size')
    assert 'parallelism-adaptation' in q['skills']
    old = (Path(q['profile']['original'])/'adapter.py').read_text(encoding='utf8')
    new = old + '\\nparallel = 16\\n'
    return dict(source=''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),
                'a/adapter.py','b/adapter.py')), why='adjust parallel size')
""", encoding="utf8")
            g = plan("从TP8适配16卡并降低TPOT")
            self.assertEqual(g["mode"], "adapt_and_optimize")
            res = local(service_spec(engine), [dict(token_ids=[1],max_new_tokens=2)],
                        [dict(token_ids=[2],max_new_tokens=2)], str(agent), 3, 30,
                        goal=g, verifier=check)
            out = Path(res["output"])
            self.assertTrue(json.loads((out/"adapt/summary.json").read_text())["complete"])
            self.assertTrue((out/"profile-0.json").is_file())
            self.assertEqual(adapter.read_bytes(),original)
