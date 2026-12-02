"""Run the sealed release searches with a separately recorded Windows resource policy."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from collections import deque
from contextlib import ExitStack, nullcontext
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import threading
from time import perf_counter, sleep
from types import ModuleType

from filelock import FileLock
import psutil

import campaign


HERE = Path(__file__).resolve().parent
WORKERS = 2
RATE = 1200  # Windows job rate units of 1/100 percent.
MAX_HOST_CPU_BEFORE_ADMISSION = 78.0
NUMERICAL_THREADS = ('BLIS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
                     'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')
RESOURCE_ENV = dict.fromkeys(NUMERICAL_THREADS, '1')


def check_admission_hold(script, args):
    if script != 'worker.py':
        return
    folder = Path(args[1]).resolve()
    dataset, seed, noise = args[2:5]
    treatment = args[args.index('--treatment') + 1]
    identity = ':'.join((treatment, dataset, seed, noise))
    if '--blind' in args:
        identity += ':blind'
    for parent in folder.parents:
        marker = parent / 'resource-hold.json'
        if (parent / 'seal.json').is_file() and marker.is_file():
            settings = campaign.read(marker)
            if identity not in settings['allowed_searches']:
                print(f'Resource hold for {identity}: {settings["reason"]}', flush=True)
                raise SystemExit(75)
            return


def cap_and_measure(core):
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    handle = wintypes.HANDLE
    kernel.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
    kernel.CreateJobObjectW.restype = handle
    kernel.GetCurrentProcess.restype = handle
    kernel.AssignProcessToJobObject.argtypes = (handle, handle)
    kernel.SetInformationJobObject.argtypes = (handle, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    kernel.QueryInformationJobObject.argtypes = (
        handle, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
    )
    job = kernel.CreateJobObjectW(None, None)
    requested = (wintypes.DWORD * 2)(5, RATE)
    observed = (wintypes.DWORD * 2)()
    if not (
        job and kernel.SetInformationJobObject(job, 15, ctypes.byref(requested), ctypes.sizeof(requested))
        and kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess())
        and kernel.QueryInformationJobObject(job, 15, ctypes.byref(observed), ctypes.sizeof(observed), None)
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    process = psutil.Process()
    process.cpu_affinity([core])
    if list(observed) != list(requested) or process.cpu_affinity() != [core]:
        raise RuntimeError('The effective worker CPU cap or affinity does not match its assigned slot')
    return job, dict(pid=process.pid, job_flags=observed[0], host_cpu_cap_percent=observed[1] / 100.,
                     logical_cpus=process.cpu_affinity(), numerical_threads=RESOURCE_ENV)


def worker(core, script, args):
    check_admission_hold(script, args)
    os.environ.update(RESOURCE_ENV)
    job, observed = cap_and_measure(core)
    print('Resource readback', json.dumps(observed, sort_keys=True), flush=True)
    if script == 'probe':
        sleep(float(args[0]))
        return
    if script not in ('worker.py', 'verify_release.py'):
        raise ValueError(f'Unknown numerical worker {script}')
    # These two adapters only replace the old resource lease and rate. The
    # sealed discovery and scoring programs execute unchanged in this process.
    slot = ModuleType('cpu_slot')
    slot.cpu_slot = nullcontext
    limit = ModuleType('cpu_limit')
    limit.cap_worker = lambda: None
    sys.modules.update(cpu_slot=slot, cpu_limit=limit)
    sys.argv = [str(HERE / script), *args]
    runpy.run_path(sys.argv[0], run_name='__main__')
    if not job:
        raise RuntimeError('Worker lost its Windows resource job')


def bind_supervisor(core):
    host_core_share = 100. / psutil.cpu_count()
    aggregate = (WORKERS - 1) * RATE / 100. + max(host_core_share, RATE / 100.)
    if aggregate > 25.:
        raise RuntimeError('This host cannot fit the supervisor and both lanes under 25% CPU')
    process = psutil.Process()
    process.cpu_affinity([core])
    if process.cpu_affinity() != [core]:
        raise RuntimeError('Could not verify supervisor affinity')
    return aggregate


class Scheduler:
    def __init__(self, checkout, root, package):
        self.checkout = checkout
        self.root = root
        self.off_root = root / 'direct-controls'
        self.package = package
        self.policy = root / 'resource-events.jsonl'
        self.lock = threading.Lock()
        self.slots = {}
        self.lane = threading.local()
        self.cases = campaign.read(campaign.FIXTURE)['cases']

    def event(self, event, **details):
        with self.lock, self.policy.open('a', encoding='utf8') as stream:
            print(json.dumps(dict(utc=campaign.utc(), event=event, **details), sort_keys=True), file=stream)

    def wait_headroom(self, script, core, dataset):
        gib = 2**30
        reserve = (4.5 if dataset == 'ns' else 2.0) * gib
        last_wait = None
        while True:
            host_cpu = psutil.cpu_percent(interval=1.0)
            memory = psutil.virtual_memory()
            with self.lock:
                committed = sum(self.slots.values())
                memory_floor = max(memory.total * .05 + 1.2 * gib, .75 * gib + reserve + committed)
                available = memory.available >= memory_floor and host_cpu <= MAX_HOST_CPU_BEFORE_ADMISSION
                if available:
                    self.slots[core] = reserve
            values = dict(script=script, dataset=dataset, core=core, cpu_percent=host_cpu,
                          available_memory_gib=memory.available / gib, required_memory_gib=memory_floor / gib)
            if available:
                self.event('admitted_resources', **values)
                return
            if last_wait is None or perf_counter() - last_wait >= 60:
                self.event('waiting_headroom', **values)
                last_wait = perf_counter()
            sleep(5)

    def child(self, script, arguments, log):
        core, dataset = self.lane.core, self.lane.dataset
        self.wait_headroom(script, core, dataset)
        environment = dict(os.environ, **RESOURCE_ENV)
        environment.update(PYTHONHASHSEED='0', EPDE_LOOP_STATS='1', PYTHONIOENCODING='utf-8')
        command = [sys.executable, '-X', 'utf8', '-u', str(Path(__file__).resolve()),
                   '_worker', str(core), script, *map(str, arguments)]
        try:
            with log.open('a', encoding='utf8') as stream:
                print(campaign.utc(), *arguments, file=stream, flush=True)
                process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=environment)
                self.event('worker_started', pid=process.pid, core=core, script=script, dataset=dataset,
                           log=str(log), cap_percent=RATE / 100.)
                while True:
                    try:
                        status = process.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        utilization = psutil.cpu_percent(interval=.5)
                        if utilization > 90.:
                            self.event('high_host_load', host_cpu_percent=utilization, pid=process.pid)
                        continue
                    break
            self.event('worker_exited', pid=process.pid, script=script, dataset=dataset, exit_code=status)
            if status:
                raise RuntimeError(f'{script} exited with status {status}. See {log}.')
        finally:
            with self.lock:
                self.slots.pop(core, None)

    def adopt(self, folder, old_pid, case):
        process = psutil.Process(old_pid)
        args = process.cmdline()
        if str(HERE / 'worker.py') not in args or str(folder) not in args or self.package not in args:
            raise ValueError('The adopted process is not the sealed in-flight release worker')
        allowed = process.cpu_affinity()
        self.event('adopted_legacy_job', pid=old_pid, logical_cpus=allowed, host_cpu_cap_percent=2)
        with self.lock:
            self.slots[allowed[0]] = 2.0 * 2**30
        try:
            process.wait()
        finally:
            with self.lock:
                self.slots.pop(allowed[0], None)
        outputs = ('archive.json.gz', 'handovers.json.gz')
        if not all((folder / file).is_file() for file in outputs):
            self.event('legacy_job_lacks_complete_products', pid=old_pid, folder=str(folder))
            return
        trace = campaign.read(folder / outputs[-1])
        identity = case['identity']
        if (trace['protocol']['release_package_sha256'] != self.package
                or trace['protocol']['worker_sha256'] != campaign.digest(HERE / 'worker.py')
                or trace['protocol']['blind'] != identity['blind']
                or trace['dataset'] != identity['dataset'] or trace['seed'] != identity['seed']
                or trace['noise_percent'] != identity['noise'] or not trace['work']['cross_slot_reorientation']
                or len(trace['checkpoints']) != case['work']['epochs']):
            raise ValueError('The in-flight worker returned evidence outside the sealed case')
        campaign.write(folder / 'search_finished.json', dict(
            package_sha256=self.package, outputs={file: campaign.digest(folder / file) for file in outputs},
            adopted_pid=old_pid, host_cpu_cap_percent=2,
        ))
        self.event('legacy_search_completed', pid=old_pid, folder=str(folder))

    def run_one(self, core, item, adoption_pid):
        treatment, number, case = item
        self.lane.core, self.lane.dataset = core, case['identity']['dataset']
        root = self.root if treatment == 'on' else self.off_root
        folder = campaign.folder_for(root, case, treatment)
        if adoption_pid is not None:
            self.adopt(folder, adoption_pid, case)
        campaign.run_case(root, self.checkout, number, case, self.package, treatment)
        return treatment, campaign.case_key(case)

    def plan(self, priority):
        roster = {campaign.case_key(case): (i, case) for i, case in enumerate(self.cases)}
        off = (self.off_root / 'registered-roster.txt').read_text(encoding='utf-8-sig').splitlines()
        primary = ('lv:30129801:0', 'burgers_inviscid:30129801:0')
        if len(roster) != 96 or len(off) != 19 or len(set(off)) != 19 or not set(off) <= set(roster):
            raise ValueError('Registered on/off configurations do not cover all required identities')
        ordered = [('on', primary[0]), ('off', primary[1]), ('on', primary[1]), ('off', primary[0])]
        for key in off[2:]:
            ordered.extend((('on', key), ('off', key)))
        remainder = (key for key in roster if ('on', key) not in ordered)
        ordered.extend(('on', key) for key in sorted(remainder, key=lambda k: (roster[k][1]['work']['elapsed_seconds'], k)))
        early = [tuple(line.split(':', 1)) for line in priority]
        if len(set(early)) != len(early) or any(pair not in ordered for pair in early):
            raise ValueError('Prioritized cases must be distinct treatment/case pairs from the registered roster')
        ordered = [*early, *(entry for entry in ordered if entry not in early)]
        return iter((flag, *roster[key]) for flag, key in ordered)

    def run(self, adopt_pid, priority, reserved_core):
        campaign.run_child = self.child
        available = psutil.Process().cpu_affinity()
        occupied = psutil.Process(adopt_pid).cpu_affinity() if adopt_pid is not None else []
        cores = [core for core in available if core not in occupied][-WORKERS:]
        if len(cores) != WORKERS:
            raise RuntimeError('Two distinct eligible logical CPU cores are required')
        if reserved_core is not None and reserved_core not in cores:
            raise ValueError('The reserved core must be one of the two assigned lanes')
        if reserved_core is not None and adopt_pid is not None:
            raise ValueError('Reserve a lane only for a fresh scheduler')
        aggregate = bind_supervisor(cores[-1])
        self.event('run_registered', supervisor_pid=os.getpid(), package_sha256=self.package,
                   scheduler_sha256=campaign.digest(Path(__file__)), cores=cores,
                   slots=WORKERS, worker_cpu_percent_ceiling=WORKERS * RATE / 100.,
                   supervisor_logical_cpus=psutil.Process().cpu_affinity(), host_cpu_percent_ceiling=aggregate,
                   admission_host_cpu_threshold=MAX_HOST_CPU_BEFORE_ADMISSION, priority=priority,
                   reserved_core=reserved_core)
        queue = deque(self.plan(priority))
        reserved = reserved_core
        with ThreadPoolExecutor(max_workers=WORKERS) as executor:
            live = {}
            while live or queue:
                if reserved is not None and (self.root / f'release-core-{reserved}.ready').is_file():
                    self.event('reserved_core_released', core=reserved)
                    reserved = None
                for core in cores:
                    if queue and core != reserved and core not in live.values():
                        future = executor.submit(self.run_one, core, queue.popleft(), adopt_pid)
                        adopt_pid = None
                        live[future] = core
                if not live:
                    sleep(2)
                    continue
                done, _ = wait(live, timeout=2, return_when=FIRST_COMPLETED)
                for task in done:
                    live.pop(task)
                    treatment, key = task.result()
                    root = self.root if treatment == 'on' else self.off_root
                    verified = campaign.report(root, self.cases, self.package, treatment)
                    self.event('verified_case', treatment=treatment, identity=key, verified=verified)


def probe():
    cores = psutil.Process().cpu_affinity()[-WORKERS:]
    aggregate = bind_supervisor(cores[-1])
    workers = [
        subprocess.Popen([sys.executable, str(Path(__file__)), '_worker', str(core), 'probe', '4'],
                         stdout=subprocess.PIPE, encoding='utf8')
        for core in cores
    ]
    sleep(1)
    if any(process.poll() is not None for process in workers):
        raise RuntimeError('CPU worker probes were not active concurrently')
    print('Concurrent probe PIDs:', [process.pid for process in workers])
    for process in workers:
        output, _ = process.communicate(timeout=20)
        if process.returncode:
            raise RuntimeError('CPU worker probe failed')
        print(output, end='')
    print(f'{len(set(cores))} distinct worker cores, aggregate cap including supervisor <= {aggregate}%')


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '_worker':
        worker(int(sys.argv[2]), sys.argv[3], sys.argv[4:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'probe'))
    parser.add_argument('--checkout', type=Path)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--adopt-pid', type=int)
    parser.add_argument('--priority', nargs='+', default=(), metavar='TREATMENT:DATASET:SEED:NOISE[:blind]')
    parser.add_argument('--reserve-core', type=int, help='Leave this lane free until its release-core-N.ready file exists')
    args = parser.parse_args()
    if args.action == 'probe':
        probe()
        return
    if args.checkout is None or args.root is None:
        parser.error('--checkout and --root are required for run')
    root, checkout = args.root.resolve(), args.checkout.resolve()
    with ExitStack() as stack:
        for path in (root, root / 'direct-controls'):
            stack.enter_context(FileLock(path / 'campaign.lock', timeout=0))
        package = campaign.seal(root, checkout, register=False)
        if campaign.seal(root / 'direct-controls', checkout, register=False) != package:
            raise RuntimeError('The on/off scientific seals disagree')
        Scheduler(checkout, root, package).run(args.adopt_pid, args.priority, args.reserve_core)


if __name__ == '__main__':
    main()
