"""Persistent, explicitly opted-in automation of the remaining Experiment 09 phases."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

sys.dont_write_bytecode = True
from experiment09 import worker
from experiment09.storage import read, write, lock, fingerprint, checked
from .scheduler import Scheduler
from . import pipeline
from .validation import (require, preflight, validate_plan, scientific_review,
                         inspect_tasks)

ORDER = pipeline.PHASES
MAX_SUBMISSIONS = 3  # Further attempts require deliberate operator investigation, not an infinite loop.
MAX_CONTROLLERS = 256


def number(value):
    return 'Non estimable' if value is None else f'{value:.6f}'


def seal():
    home = worker.HOME
    files = list((home / 'automation09').glob('*.py')) + [
        home / 'slurm' / n for n in ('orchestrator_job.sh', 'remaining_job.sh', 'remaining_continue.sh')]
    return {str(p.relative_to(home)): hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
            for p in files}


class Engine:
    def __init__(self, run, scheduler=None, now=time.time):
        self.run = run
        self.scheduler = scheduler or Scheduler()
        self.now = now
        self.directory = run.root / pipeline.REVISION / 'automation'
        self.path = self.directory / 'state.json'
        self.plan_cache = {}

    @property
    def lock_path(self):
        return self.directory / 'orchestrator.lock'

    def load(self):
        state = read(self.path)
        require(state['run'] == self.run.name and state['seal'] == seal(), 'Automation/source scripts changed since launch')
        return state

    def save(self, state):
        state['updated'] = self.now()
        write(self.path, state)

    def tag(self, phase=None):
        return 'e09-' + self.run.name + '-' + (phase or 'control')

    def event(self, state, kind, **values):
        state.setdefault('events', []).append(dict(time=self.now(), kind=kind, **values))
        self.save(state)

    def submit_once(self, state, kind, phase, args):
        require(not state.get('pending_submission'), 'Unresolved submission: reconcile before retry')
        # Intent is durable before sbatch. Never blindly repeat an ambiguous call.
        state['pending_submission'] = dict(kind=kind, phase=phase, name=self.tag(phase), args=args)
        self.save(state)
        job = self.scheduler.submit(args)
        self.record_job(state, job)
        return job

    def record_job(self, state, job):
        request = state.pop('pending_submission')
        if request['kind'] == 'training':
            record = state.setdefault('submissions', {}).setdefault(request['phase'], [])
            record.append(dict(job=job, time=self.now()))
            state['retry_allowed'] = False
            state.setdefault('absent_since', {}).pop(request['phase'], None)
        else:
            state.setdefault('controllers', []).append(job)
        self.event(state, 'submitted', job=job, submission_kind=request['kind'], phase=request['phase'], name=request['name'])

    def reconcile_live(self, state, live, exclude=None):
        pending = state.get('pending_submission')
        if not pending:
            return
        # A known earlier allocation with this name must not be mistaken for the new one.
        known = set(state.get('controllers', []))
        known.update(x['job'] for records in state.get('submissions', {}).values() for x in records)
        candidates = [job for job, value in live.items() if value['name'] == pending['name']
                      and job != exclude and job not in known]
        require(len(candidates) == 1, 'Ambiguous submission. Use resolve only after checking squeue/sacct; no automatic resubmission.')
        self.record_job(state, candidates[0])

    def start(self, cap):
        # A full Phase A validation before any submission or workflow-state creation.
        data, opts = preflight(self.run)
        plan = validate_plan(self.run, 'phase_a', data, opts)
        require(all(r['state'] == 'done' for r in inspect_tasks(self.run, 'phase_a', plan)), 'Phase A tasks are not all done')
        review = pipeline.approve(self.run, 'phase_a')
        require(1 <= cap <= 8, 'Concurrency must be between 1 and 8')
        self.directory.mkdir(parents=True, exist_ok=True)
        with lock(self.lock_path, blocking=False):
            live = self.scheduler.live()
            if self.path.exists():
                state = self.load()
                if state['state'] == 'complete':
                    print('Workflow already complete; nothing submitted.')
                    return
                self.reconcile_live(state, live)
                require(state['cap'] == cap, 'Keep the original orchestration concurrency')
                for phase in ORDER[:state['index']]:
                    previous = validate_plan(self.run, phase, data, opts)
                    review = scientific_review(self.run, phase, previous, data)
                    prerequisite = worker.prerequisite if phase == 'phase_a' else pipeline.prerequisite
                    require(prerequisite(self.run, phase) == review
                            and state['approved'].get(phase) == fingerprint(review), 'Earlier approved phase changed: ' + phase)
            else:
                state = dict(schema=2, revision=pipeline.REVISION, run=self.run.name, state='active', index=1, cap=cap,
                             seal=seal(), submissions={}, controllers=[],
                             approved={'phase_a': fingerprint(review)}, events=[])
            state.update(state='active', retry_allowed=True)
            self.save(state)
            existing = [j for j, v in live.items() if v['name'] == self.tag()]
            if existing:
                print('Controller already queued/running: ' + ', '.join(existing))
                return
            recent = [e for e in state['events'] if e['kind'] == 'submitted' and e.get('submission_kind') == 'controller']
            if recent and self.now() - recent[-1]['time'] < 120:
                print('Controller submission recently acknowledged; waiting for scheduler visibility. Nothing resubmitted.')
                return
            require(len(state['controllers']) < MAX_CONTROLLERS, 'Controller limit reached')
            args = ['--job-name=' + self.tag(), '--export=ALL', 'slurm/orchestrator_job.sh', self.run.name]
            job = self.submit_once(state, 'controller', None, args)
            print('Submitted controller ' + job)

    def ensure_guard(self, state, current, live):
        if state.get('guard_for') == current and state.get('guard_job') in live:
            return
        require(len(state['controllers']) < MAX_CONTROLLERS, 'Controller handoff limit reached')
        args = ['--job-name=' + self.tag(), '--dependency=afterany:' + current,
                '--export=ALL', 'slurm/orchestrator_job.sh', self.run.name]
        state['guard_for'] = current
        job = self.submit_once(state, 'controller', None, args)
        state['guard_job'] = job
        self.save(state)

    def tick(self, state, data, opts, live):
        require(state['state'] == 'active', 'Workflow is not active')
        phase = ORDER[state['index']]
        require(self.run.state(phase) == 'active', phase + ' is paused/cancelled; not automatically overridden')
        if not self.run.plan_path(phase).exists():
            require(phase != 'phase_a', 'Never plan or train Phase A')
            pipeline.make_plan(self.run, phase, Path(read(self.run.plan_path('phase_a'))['workbook']), opts)
        raw_plan = read(self.run.plan_path(phase))
        predecessors = {p: fingerprint(pipeline.prerequisite(self.run, p)) for p in pipeline.PREVIOUS.get(phase, ())}
        cache_key = fingerprint([raw_plan, opts, data.identity(), predecessors])
        if self.plan_cache.get(phase) != cache_key:
            validate_plan(self.run, phase, data, opts)
            self.plan_cache[phase] = cache_key
        plan = raw_plan
        tasks = inspect_tasks(self.run, phase, plan)
        jobs = [j for j, v in live.items() if v['name'] == self.tag(phase)]
        # Respect original manually submitted phase jobs too, even if their names differ.
        known = {r.get('successor', r.get('job', '')).split('_')[0] for r in tasks}
        known.update(x['job'] for x in state['submissions'].get(phase, []))
        jobs = sorted(set(jobs) | (known & set(live)))
        require(not any(v['name'] == 'exp09' and j not in known for j, v in live.items()),
                'Untracked original exp09 job still queued/running; reconcile before automated submission')
        if jobs:
            if state.setdefault('absent_since', {}).pop(phase, None) is not None:
                self.save(state)
            return 'waiting'
        if all(r['state'] == 'done' for r in tasks):
            review = pipeline.approve(self.run, phase)
            old = state['approved'].get(phase)
            require(old is None or old == fingerprint(review), 'Approved scientific review changed')
            state['approved'][phase] = fingerprint(review)
            self.event(state, 'validated_approved', phase=phase, review=fingerprint(review))
            if phase == 'bootstrap':
                self.final_report(state)
                state['state'] = 'complete'
            else:
                state['index'] += 1
            self.save(state)
            return 'advanced'
        require(phase != 'phase_a', 'Incomplete A: will never resubmit its fits')
        attempts = state['submissions'].get(phase, [])
        if attempts and self.now() - attempts[-1]['time'] < 120:
            return 'waiting'  # Queue visibility and receipt propagation grace period.
        if attempts:
            hard_failure = any(r['state'] in ('failed', 'retry_limit', 'stopped', 'requeue_failed') for r in tasks)
            if not state.get('retry_allowed') and not hard_failure:
                absent = state.setdefault('absent_since', {})
                if phase not in absent:
                    absent[phase] = self.now()
                    self.save(state)
                if self.now() - absent[phase] < 180:
                    return 'waiting'  # Do not mistake a transient requeue/accounting gap for failure.
            require(state.get('retry_allowed'), phase + ': unfinished after allocation; inspect failure, then rerun start to authorize recovery')
        require(len(attempts) < MAX_SUBMISSIONS, phase + ': recovery submission limit reached')
        require(not any(r['state'] in ('paused', 'cancelled') for r in tasks), 'Paused/cancelled task: operator action required')
        pending = [str(i) for i, r in enumerate(tasks) if r['state'] != 'done']
        require(pending, 'No tasks to submit')
        args = ['--job-name=' + self.tag(phase), '--export=ALL,EXP09_CONTINUATION=requeue',
                '--array=' + ','.join(pending) + '%' + str(state['cap']),
                'slurm/remaining_job.sh', phase, self.run.name]
        self.submit_once(state, 'training', phase, args)
        return 'submitted'

    def controller(self):
        current = os.environ.get('SLURM_JOB_ID', '')
        require(current.isdecimal(), 'Controller must run in a SLURM allocation')
        deadline = time.monotonic() + 13500  # 3h45; standby afterany controller handles timeout/crash.
        try:
            with lock(self.lock_path, blocking=False):
                state = self.load()
                if state['state'] != 'active':
                    return
                live = self.scheduler.live()
                self.reconcile_live(state, live, exclude=current)
                self.ensure_guard(state, current, live)
            data, opts = preflight(self.run)
            from .historical import audit
            audit(data, opts)
            while time.monotonic() < deadline:
                with lock(self.lock_path, blocking=False):
                    state = self.load()
                    if state['state'] != 'active':
                        return
                    live = self.scheduler.live()
                    self.reconcile_live(state, live, exclude=current)
                    outcome = self.tick(state, data, opts, live)
                    if state['state'] == 'complete':
                        return
                if outcome != 'advanced':
                    time.sleep(30)
        except Exception:
            # Scientific/scheduler failures stop the chain. The standby exits without submitting another.
            with lock(self.lock_path):
                state = read(self.path)
                state['state'] = 'blocked'
                self.event(state, 'failure', error=traceback.format_exc())
            raise

    def final_report(self, state):
        reviews = {p: pipeline.prerequisite(self.run, p) for p in ORDER}
        lines = ['# Expérience 09 — rapport final automatisé', '',
                 'Toutes les phases ont passé les critères techniques et scientifiques prédéfinis.',
                 'Cette approbation automatique certifie la cohérence du protocole et des résultats ; elle ne certifie ni supériorité clinique ni significativité causale.', '',
                 'Cibles historiques : g prédit GSM=1 (GBM=0), m prédit œdème Y=1. Le signe de θ se lit selon cette définition de la cible.', '',
                 '## Sélections internes par pli externe', '',
                 '| Phase | Pli (0-based) | Configuration | LL_g | LL_m | LL combinée | SD seeds |',
                 '|---|---|---|---|---|---|---|']
        for phase in pipeline.SELECTION[1:]:
            for outer, rows in reviews[phase]['ranking'].items():
                r = rows[0]
                lines.append(f"| {phase} | {outer} | `{json.dumps(r['config'])}` | {r['LL_g']:.6f} | {r['LL_m']:.6f} | {r['combined']:.6f} | {number(r['seed_sd'])} |")
        lines += ['', '## Progression par entraînement progressif (D2)', '',
                  '| Pli | Loss du gagnant | Écart-type entre seeds |', '|---|---:|---:|']
        for outer, rows in reviews['phase_d2']['ranking'].items():
            for r in rows[:1]:
                lines.append(f"| {outer} | {r['combined']:.6f} | {number(r['seed_sd'])} |")
        lines += ['', 'D1 et le data re-uploading sont exclus de cette révision. Tous les circuits conservent un unique encodage RY.']
        ev = reviews['evaluation']
        lines += ['', '## Évaluation externe imbriquée (seed principal)', '',
                  '| Modèle | LL_g | LL_m | LL combinée | θ | SE analytique |', '|---|---|---|---|---|---|']
        for name, r in ev['by_seed'][str(ev['primary_seed'])]['models'].items():
            lines.append(f"| {name} | {r['LL_g']:.6f} | {r['LL_m']:.6f} | {r['combined']:.6f} | {r['theta']:.6f} | {r['se']:.6f} |")
        b = reviews['bootstrap']
        lines += ['', '## Configuration figée et bootstrap conditionnel', '',
                  'Configuration figée choisie par la règle modale des gagnants internes, et non selon le test externe :',
                  '```json', json.dumps(ev['frozen'], indent=2), '```', '',
                  f"Tirages demandés : {b['n_requested']}. Acceptés : {b['n_accepted']}. Rejetés : {len(b['rejected'])}.", '',
                  '| Type | Modèle / différence | θ moyen | SD bootstrap | IC percentile 95 % |', '|---|---|---|---|---|']
        for kind in ('models', 'differences'):
            for name, r in b[kind].items():
                ci = r['ci']
                interval = 'Non estimable' if ci is None else f'[{ci[0]:.6f}, {ci[1]:.6f}]'
                lines.append(f"| {kind} | {name} | {r['mean']:.6f} | {number(r['sd'])} | {interval} |")
        from .historical import export_comparison
        historical = export_comparison(self.run.directory('bootstrap'),
            [checked(self.run.bootstrap_path(i), dict(plan=fingerprint(read(self.run.plan_path('bootstrap'))), iteration=i))
             for i in read(self.run.plan_path('bootstrap'))['units']])
        lines += ['', 'Le détail de comparaison historique est dans `EXPERIMENT_09_HISTORICAL_COMPARISON.md`, avec `historical_summary.csv`, `historical_paired_differences.csv`, `historical_bootstrap_estimates.csv` et les figures.']
        lines += ['', '## Interprétation et limites', '',
                  'Les comparaisons prédictives reposent sur les mêmes partitions. Les différences bootstrap de θ ne sont pas des différences de log-loss.',
                  'Le bootstrap est conditionnel à la configuration figée et ne répète pas sa sélection. La configuration modale est issue de la même cohorte : ses performances figées ne remplacent pas une validation indépendante.',
                  '183 patients, déséquilibre de l’œdème, incertitude et hypothèses d’identification causale limitent les conclusions. Un θ positif ne prouve pas un effet causal significatif.',
                  'Les détails complets, variabilités des seeds, diagnostics et rejets restent dans les exports de chaque phase.', '',
                  '## Provenance', '', '```json', json.dumps(dict(identity=read(self.run.plan_path('phase_a'))['identity'], approvals=state['approved']), indent=2), '```']
        from .historical import export_comparison
        bootstrap_plan = read(self.run.plan_path('bootstrap'))
        bootstrap_draws = [checked(self.run.bootstrap_path(i), dict(plan=fingerprint(bootstrap_plan), iteration=i))
                           for i in bootstrap_plan['units']]
        export_comparison(self.run.directory('bootstrap'), bootstrap_draws)
        path = self.directory / 'EXPERIMENT_09_AUTOMATED_FINAL_REPORT.md'
        json_path = self.directory / 'final_results.json'
        if json_path.exists():
            require(read(json_path) == reviews, 'Existing consolidated JSON differs; refusing overwrite')
        else:
            write(json_path, reviews)
        text = '\n'.join(lines) + '\n'
        if path.exists():
            require(path.read_text(encoding='utf-8') == text, 'Existing final report differs; refusing overwrite')
        else:
            # Atomic JSON companion is the authoritative resumable representation.
            temporary = path.with_suffix('.pending')
            temporary.write_text(text, encoding='utf-8')
            os.replace(temporary, path)

    def monitor(self, failures=False):
        state = read(self.path) if self.path.exists() else {}
        if failures:
            print(json.dumps([e for e in state.get('events', []) if e['kind'] == 'failure'], indent=2))
            for phase in ORDER:
                for p in sorted((self.run.directory(phase) / 'tasks').glob('*.failure.*.json')):
                    print(str(p)); print(json.dumps(read(p), indent=2))
            if state.get('pending_submission'):
                print('UNRESOLVED SUBMISSION:', json.dumps(state['pending_submission']))
            return
        live = self.scheduler.live()
        progress = []
        for phase in ORDER:
            if not self.run.plan_path(phase).exists():
                progress.append(dict(phase=phase, status='not_planned')); continue
            plan = read(self.run.plan_path(phase))
            tasks = inspect_tasks(self.run, phase, plan)
            approval = 'missing'
            if self.run.approval_path(phase).exists():
                try:
                    worker.prerequisite(self.run, phase)
                    approval = 'hash_valid'  # Full scientific verification is done by controller, not this light view.
                except Exception:
                    approval = 'INVALID'
            complete = (sum(self.run.bootstrap_path(i).exists() for i in plan['units']) if phase == 'bootstrap'
                        else sum(self.run.unit_path(u['uid']).exists() for u in plan['units']))
            progress.append(dict(phase=phase, tasks=dict(Counter(t['state'] for t in tasks)),
                                 complete_units=complete, remaining_units=len(plan['units'])-complete,
                                 approval=approval, reports=str(self.run.directory(phase))))
        names = {self.tag()} | {self.tag(p) for p in ORDER}
        jobs = {j: v for j, v in live.items() if v['name'] in names}
        print(json.dumps(dict(state=state.get('state', 'not_started'), current_phase=ORDER[min(state.get('index', 0), len(ORDER)-1)],
                              approved_phases=len(state.get('approved', {})), total_phases=len(ORDER), phases=progress,
                              live_jobs=jobs, logs=str(worker.HOME / 'logs'), automation=str(self.directory)), indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('start', 'control', 'status', 'failures', 'resolve'))
    p.add_argument('run', nargs='?', default='exp09')
    p.add_argument('--dry-run', action='store_true', help='Read-only validation; no scheduler calls, files, reports or approvals written')
    p.add_argument('--cap', type=int, default=int(os.environ.get('EXP09_ARRAY_CAP', '8')))
    p.add_argument('--artifacts', type=Path, help='Dry-run only: downloaded root containing results/ and checkpoints/')
    p.add_argument('--workbook', type=Path, help='Dry-run only: local mapping of the recorded workbook; never changes a manifest')
    resolution = p.add_mutually_exclusive_group()
    resolution.add_argument('--job')
    resolution.add_argument('--not-submitted', action='store_true')
    args = p.parse_args()
    run = pipeline.Run(args.run)
    if args.artifacts:
        require(args.dry_run, '--artifacts is allowed only in read-only dry-run mode')
        run.root = args.artifacts / 'results' / args.run
        run.cache = args.artifacts / 'checkpoints' / args.run
    require(args.workbook is None or args.dry_run, '--workbook mapping is read-only dry-run only')
    e = Engine(run)
    if args.dry_run:
        require(args.action == 'start', 'Use start --dry-run')
        data, opts = preflight(run, args.workbook)
        plan = validate_plan(run, 'phase_a', data, opts)
        scientific_review(run, 'phase_a', plan, data)
        require(all(r['state'] == 'done' for r in inspect_tasks(run, 'phase_a', plan)), 'A task receipt incomplete')
        if not (worker.HOME / 'configs/remaining_workflow.json').exists():
            raise ValueError('Historical reference workflow config is missing')
        from .historical import audit
        audit(data, opts)
        for phase in ORDER[1:]:
            if run.plan_path(phase).exists():
                from .validation import validate_plan as revised_validate_plan
                revised_validate_plan(run, phase, data, opts)
        print('DRY RUN OK: A verified; no scheduler calls, submissions, training, approvals or files written.')
        print('Planned sequence: ' + ' -> '.join(ORDER))
    elif args.action == 'start':
        e.start(args.cap)
    elif args.action == 'control':
        e.controller()
    elif args.action in ('status', 'failures'):
        e.monitor(args.action == 'failures')
    else:
        require(bool(args.job) or args.not_submitted, 'Specify --job ID or --not-submitted after operator reconciliation')
        with lock(e.lock_path, blocking=False):
            state = e.load()
            require(state.get('pending_submission'), 'No unresolved submission')
            if args.job:
                e.scheduler.confirm(args.job, state['pending_submission']['name'])
                e.record_job(state, args.job)
            else:
                e.event(state, 'operator_confirmed_not_submitted', request=state.pop('pending_submission'))


if __name__ == '__main__':
    main()
