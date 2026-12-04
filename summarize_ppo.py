"""Build a provenance-linked results summary from actual experiment artifacts."""
import argparse,json,hashlib
import numpy as np
from runtime import ROOT
from ppo_config import config_dict

p=argparse.ArgumentParser();p.add_argument('--run',default='artifacts/ppo/run_001');a=p.parse_args()
run=ROOT/a.run;training=json.loads((run/'training.json').read_text())
evaluation=json.loads((ROOT/'artifacts/ppo/evaluation/evaluation.json').read_text())
corners=json.loads((ROOT/'artifacts/ppo/corner_evaluation/evaluation.json').read_text())
demos=json.loads((ROOT/'artifacts/ppo/demos/demo_results.json').read_text())
checks=json.loads((ROOT/'artifacts/ppo/validation_checks.json').read_text())
source_files=['ppo_config.py','ppo_env.py','ppo_metrics.py','ppo_policy.py','train_ppo.py','evaluate_ppo.py','record_ppo.py']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
base=evaluation['fixed_parameter_baseline']['episodes'];learned=evaluation['episodes']
assert len(base)==len(learned)
assert all(x['seed']==y['seed'] for x,y in zip(base,learned))
paired=dict(both_succeed=sum(x['success'] and y['success'] for x,y in zip(base,learned)),
            ppo_only_succeeds=sum(not x['success'] and y['success'] for x,y in zip(base,learned)),
            baseline_only_succeeds=sum(x['success'] and not y['success'] for x,y in zip(base,learned)),
            both_fail=sum(not x['success'] and not y['success'] for x,y in zip(base,learned)))
result=dict(task=config_dict(),training_complete=training['completed'],
    training_episodes=training['total_training_episodes'],iterations=len(training['history']),
    training_wall_seconds=training['wall_seconds'],best_iteration=training['best_iteration'],
    checkpoint_sha256=sha(run/'best.pt'),checkpoint=str(run/'best.pt'),
    held_out=evaluation['summary'],fixed_parameter_baseline=evaluation['fixed_parameter_baseline']['summary'],
    paired_comparison=paired,corner_stress=corners['summary'],
    demo_attempts=demos['attempts'],demo_successes=demos['success_count'],
    demos=[dict(seed=r['seed'],success=r['success'],video=r['video'],gravity_check_passed=r['gravity_check_passed'],
                free_flight_median_az_m_s2=r['free_flight_median_az_m_s2']) for r in demos['episodes']],
    validation_checks=checks,source_sha256={f:sha(ROOT/f) for f in source_files},
    limitations=['One cup, limited planar position randomization, fixed ball/cup geometry and dynamics.',
        'PPO chooses one throw macro-action per episode; IK grasp/lift and trajectory execution are scripted.',
        'Simulator ground-truth ball/cup positions; no visual perception or online feedback correction.',
        'Results are simulator-only. Real motor/friction/release calibration and deployment remain future work.',
        'Demonstration videos are selected successful cases; full evaluation retains every failure.'])
replay_path=ROOT/'artifacts/ppo/replay/demo_results.json'
if replay_path.exists():
    replay=json.loads(replay_path.read_text())['episodes'][0]
    original=np.load(ROOT/f'artifacts/ppo/demos/ppo_seed_{replay["seed"]}.npz')
    repeated=np.load(ROOT/f'artifacts/ppo/replay/ppo_seed_{replay["seed"]}.npz')
    error=float(np.max(np.abs(original['ball']-repeated['ball'])))
    result['saved_macro_action_replay']=dict(seed=replay['seed'],success=replay['success'],
        gravity_check_passed=replay['gravity_check_passed'],max_ball_coordinate_difference_m=error)
(ROOT/'artifacts/ppo/RESULTS.json').write_text(json.dumps(result,indent=2))
print(json.dumps({k:result[k] for k in ['training_episodes','best_iteration','held_out','fixed_parameter_baseline','paired_comparison','corner_stress','demo_successes']},indent=2))
