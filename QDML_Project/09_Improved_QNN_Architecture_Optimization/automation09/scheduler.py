"""Narrow SLURM adapter, injectable in tests. No shell-evaluated commands."""
import getpass
import re
import subprocess


class Scheduler:
    def __init__(self, invoke=subprocess.run):
        self.invoke = invoke

    def live(self):
        r = self.invoke(['squeue', '--noheader', '--array', '--user', getpass.getuser(),
                         '--format=%i|%j|%T'], check=True, capture_output=True, text=True)
        jobs = {}
        for line in r.stdout.splitlines():
            ident, name, state = line.strip().split('|')
            root = ident.split('_')[0]
            if not root.isdecimal():
                raise ValueError('Unrecognized SLURM job ID: ' + ident)
            jobs[root] = dict(name=name, state=state)
        return jobs

    def submit(self, args):
        r = self.invoke(['sbatch', '--parsable', *args], check=True, capture_output=True, text=True)
        if not re.fullmatch(r'[0-9]+(?:;[^\s;]+)?', r.stdout.strip()):
            raise RuntimeError('Ambiguous sbatch response: ' + r.stdout)
        return r.stdout.strip().split(';')[0]

    def confirm(self, job, name):
        if not job.isdecimal():
            raise ValueError('Invalid job ID')
        r = self.invoke(['sacct', '-n', '-X', '-j', job, '--format=JobID%128,JobName%128', '--parsable2'],
                        check=True, capture_output=True, text=True)
        entries = [[field.strip() for field in line.split('|')] for line in r.stdout.splitlines()]
        if not any(len(row) >= 2 and (row[0] == job or row[0].startswith(job + '_')) and row[1] == name for row in entries):
            raise ValueError('sacct does not confirm this job/name pair')
