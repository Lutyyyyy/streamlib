from multiprocessing import get_context
from multiprocessing.process import BaseProcess
from os import environ, getpid
from sys import stderr

from psutil import Process


VERBOSE = int(environ.get('VERBOSE', '0'))
SLEEP_PERIOD = float(environ.get('WATCHDOG_PERIOD', '100')) / 1000.0  # in msec
WIDTH = int(environ.get('PLOT_WIDTH', '100')) // 5 * 5


class MemoryWatchdog:  # pragma: no cover
    """
    Watch the test process's RSS from a separate spawned process.
    This avoids running a watchdog thread when the tested code forks.
    Watchdog may be configured using the environment variables above.
    """

    def __init__(self, limit: int, is_baseline: bool = False) -> None:
        context = get_context('spawn')
        self._stop_event = context.Event()
        self._ready_event = context.Event()
        self._maximum_memory_usage = context.Value('Q', 0)
        self._pid = getpid()
        self._process: BaseProcess | None = None
        self.limit = limit
        self.limit_in_kib = limit // 1024
        self._is_baseline = is_baseline

        if VERBOSE:
            # To not interfere with pytest output.
            print('', file=stderr)
            header = ''
            for i in range(0, WIDTH - 10, 10):
                marking_in_kib = (i * self.limit // WIDTH) // 1024
                header += str(marking_in_kib).ljust(10)
            header = header.ljust(WIDTH)
            header += str(self.limit_in_kib)
            header = ' ' * 10 + header
            print(header, file=stderr)

    @property
    def maximum_memory_usage(self) -> int:
        return self._maximum_memory_usage.value

    def start(self) -> None:
        if self._process is not None:
            raise RuntimeError('Memory watchdog can only be started once')
        process = get_context('spawn').Process(target=self.run)
        process.start()
        self._process = process
        # Do not let a short callback finish before the first RSS sample.
        while not self._ready_event.wait(0.1):
            if process.exitcode is not None:
                process.join()
                raise RuntimeError(f'Memory watchdog exited with code {process.exitcode} before starting')

    def run(self) -> None:
        process = Process(self._pid)
        while True:
            usage = process.memory_info().rss
            usage_in_kib = usage // 1024
            self._maximum_memory_usage.value = max(self.maximum_memory_usage, usage)

            if VERBOSE:
                line = str(usage_in_kib).ljust(9) + '|' + '=' * min(WIDTH, usage * WIDTH // self.limit)
                if usage > self.limit:
                    line += min(10, (usage - self.limit) * WIDTH // self.limit) * 'X'
                print(line, file=stderr)

            self._ready_event.set()
            if self._stop_event.is_set():
                break
            self._stop_event.wait(SLEEP_PERIOD)

        if not self._is_baseline:
            print('Maximum memory usage / limit (in KiB):',
                  self.maximum_memory_usage // 1024, '/', self.limit // 1024, file=stderr)

    def stop(self) -> None:
        self._stop_event.set()

    def join(self) -> None:
        if self._process is None:
            raise RuntimeError('Memory watchdog has not been started')
        self._process.join()
        if self._process.exitcode != 0:
            raise RuntimeError(f'Memory watchdog exited with code {self._process.exitcode}')
