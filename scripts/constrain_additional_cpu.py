"""Reserve host CPUs by constraining only the configured DaLA process trees.

Existing threads are constrained individually; future descendants inherit their
parent's affinity. Re-run after any manually launched campaign supervisor.
"""
import argparse
import json
import os
from pathlib import Path

import psutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('config/additional_v2_campaign.json'))
    parser.add_argument('--reserve-logical', type=int, default=64)
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    allowed = config.get('cpu_affinity')
    if allowed is None:
        packages = {}
        for cpu in psutil.Process().cpu_affinity():
            topology = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
            package = int((topology/'physical_package_id').read_text())
            core = int((topology/'core_id').read_text())
            packages.setdefault(package, {}).setdefault(core, []).append(cpu)
        groups = [list(cores.values()) for _, cores in sorted(packages.items())]
        reserved = []
        while len(reserved) < args.reserve_logical:
            for group in groups:
                if group and len(reserved) < args.reserve_logical:
                    reserved.extend(group.pop(0))
            if not any(groups) and len(reserved) < args.reserve_logical:
                raise ValueError('Insufficient CPUs to reserve')
        allowed = sorted(set(psutil.Process().cpu_affinity()) - set(reserved))
        if not allowed:
            raise ValueError('Reservation leaves no DaLA CPUs')
        config['cpu_affinity'] = allowed
        config['reserved_logical_cpus'] = sorted(reserved)
    processes = {}
    for pid in set(config['scaled_processes'].values()) | {config['pid']}:
        try:
            parent = psutil.Process(pid)
            if 'scripts.run_additional_v2' not in parent.cmdline():
                continue
            for process in [parent] + parent.children(recursive=True):
                processes[process.pid] = process
        except psutil.NoSuchProcess:
            continue
    threads = 0
    for process in processes.values():
        try:
            for thread in process.threads():
                try:
                    os.sched_setaffinity(thread.id, allowed)
                    threads += 1
                except ProcessLookupError:
                    pass
        except psutil.NoSuchProcess:
            pass
    temporary = args.config.with_suffix('.tmp')
    temporary.write_text(json.dumps(config, indent=2)+'\n')
    temporary.replace(args.config)
    args.receipt.write_text(json.dumps(dict(allowed=allowed,
        reserved=config['reserved_logical_cpus'], processes=sorted(processes),
        threads_constrained=threads), indent=2)+'\n')
    print(f'Constrained {len(processes)} processes/{threads} threads to {len(allowed)} logical CPUs')


if __name__ == '__main__':
    main()
