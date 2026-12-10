#!/usr/bin/env python3
"""rate_limit_proxy.py - a local HTTP CONNECT proxy that caps the total download rate.

Why: the data rebuild (scripts/prepare_data_1p5.sh) pulls several TB from public cloud
buckets, and this host has a single shared 1 Gbps uplink. Concurrency is not a usable
throttle there - gcsfs with only 8 concurrent connections reached 112 MiB/s within one second
(2026-12-11) - so every download is routed through this proxy instead and all tunnels share one
token schedule. TLS is end-to-end (CONNECT tunnelling); the proxy only paces bytes and never
sees the content.

    rate_limit_proxy.py --listen 127.0.0.1:18443 --budget-mib 30 --budget-file F --log L

- --budget-mib: initial cap in MiB/s for the sum of all tunnels (upstream -> client only).
- --budget-file: when this file exists its content (one number, MiB/s) overrides --budget-mib;
  it is re-read whenever its mtime changes, so the cap can be changed while running.
- --max-tunnels: concurrent CONNECT tunnels; further clients wait for a slot (they are not
  rejected), which also bounds the number of concurrent cloud requests.
- Plain-HTTP requests are refused (everything here is HTTPS).
- Every --log-interval seconds one line is appended to --log: bytes total, rate over the
  interval, tunnels. Throughput converges to the cap only when enough data is requested.

Exit on SIGTERM/SIGINT. asyncio + standard library only.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import contextlib
import os
import signal
import sys
import time

CHUNK = 128 * 1024
MIB = 1024 * 1024


class Pacer:
    """One schedule for all tunnels: every chunk gets `len / rate` seconds of exclusive time."""

    def __init__(self, rate_bps: float):
        self.rate = rate_bps
        self.lock = asyncio.Lock()
        # a little starting credit so a single small request is not delayed by the schedule
        self.next_free = time.monotonic() - 4 * MIB / rate_bps

    async def pace(self, nbytes: int) -> None:
        async with self.lock:
            now = time.monotonic()
            start = max(now, self.next_free)
            self.next_free = start + nbytes / self.rate
        delay = start - now
        if delay > 0:
            await asyncio.sleep(delay)


class Stats:
    def __init__(self) -> None:
        self.total = 0
        self.tunnels_opened = 0
        self.active = 0
        self.refused = 0
        self.failed = 0
        self.recent: collections.deque[tuple[float, int]] = collections.deque()

    def add(self, n: int) -> None:
        self.total += n
        now = time.monotonic()
        self.recent.append((now, n))

    def rate(self, window: float) -> float:
        cutoff = time.monotonic() - window
        while self.recent and self.recent[0][0] < cutoff:
            self.recent.popleft()
        return sum(n for _, n in self.recent) / window


class Proxy:
    def __init__(self, listen: str, budget_mib: float, budget_file: str | None, max_tunnels: int, log=None,
                 log_interval: float = 30.0):
        host, port = listen.rsplit(":", 1)
        self.host, self.port = host, int(port)
        self.budget_mib = budget_mib
        self.budget_file = budget_file
        self.pacer = Pacer(budget_mib * MIB)
        self.slots = asyncio.Semaphore(max_tunnels)
        self.max_tunnels = max_tunnels
        self.stats = Stats()
        self.log = log or sys.stdout
        self.log_interval = log_interval
        self._budget_mtime: float | None = None

    def say(self, message: str) -> None:
        print(f"[{time.strftime('%m-%d %H:%M:%S')}] {message}", file=self.log, flush=True)

    def refresh_budget(self) -> None:
        """The budget file (MiB/s) wins over --budget-mib; re-read when it changes."""
        if not self.budget_file:
            return
        try:
            mtime = os.stat(self.budget_file).st_mtime
        except OSError:
            return
        if mtime == self._budget_mtime:
            return
        try:
            value = float(open(self.budget_file).read().split()[0])
        except (OSError, ValueError, IndexError):
            return
        if value > 0:
            self._budget_mtime = mtime
            self.budget_mib = value
            self.pacer.rate = value * MIB
            self.say(f"budget set to {value:g} MiB/s")

    async def pump_down(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """upstream -> client, paced."""
        while True:
            data = await reader.read(CHUNK)
            if not data:
                break
            await self.pacer.pace(len(data))
            writer.write(data)
            await writer.drain()
            self.stats.add(len(data))

    async def pump_up(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """client -> upstream (requests, ACKs): not paced."""
        while True:
            data = await reader.read(64 * 1024)
            if not data:
                break
            writer.write(data)
            await writer.drain()

    async def handle(self, cr: asyncio.StreamReader, cw: asyncio.StreamWriter) -> None:
        peer = cw.get_extra_info("peername")
        try:
            head = await asyncio.wait_for(cr.readuntil(b"\r\n\r\n"), timeout=60)
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, asyncio.TimeoutError, OSError):
            self.stats.failed += 1
            cw.close()
            return
        parts = head.split(b"\r\n", 1)[0].decode("latin-1").split()
        method, target = parts[0], (parts[1] if len(parts) > 1 else "")
        if method.upper() != "CONNECT" or ":" not in target:
            self.stats.refused += 1
            cw.write(b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Length: 0\r\n\r\n")
            await cw.drain()
            cw.close()
            return
        host, port = target.rsplit(":", 1)
        async with self.slots:
            self.stats.tunnels_opened += 1
            self.stats.active += 1
            try:
                ur, uw = await asyncio.open_connection(host, int(port))
            except OSError as error:
                self.stats.failed += 1
                cw.write(f"HTTP/1.1 502 Bad Gateway\r\nConnection: close\r\nContent-Length: 0\r\n\r\n".encode())
                await cw.drain()
                cw.close()
                self.stats.active -= 1
                return
            cw.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            await cw.drain()
            tasks = [asyncio.create_task(self.pump_down(ur, cw)), asyncio.create_task(self.pump_up(cr, uw))]
            try:
                done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                for task in done:
                    if task.cancelled():
                        continue
                    error = task.exception()
                    if error is not None and not isinstance(error, (ConnectionError, asyncio.TimeoutError)):
                        raise error
            finally:
                for writer_ in (cw, uw):
                    with contextlib.suppress(OSError):
                        writer_.close()
                self.stats.active -= 1
        _ = peer

    async def report(self) -> None:
        last_total = 0
        while True:
            await asyncio.sleep(self.log_interval)
            now_total = self.stats.total
            self.say(f"down {now_total - last_total} B in {self.log_interval:g}s = "
                     f"{(now_total - last_total) / self.log_interval / MIB:.2f} MiB/s "
                     f"(cap {self.budget_mib:g}) | total {now_total / 2**30:.2f} GiB | "
                     f"tunnels active {self.stats.active}, opened {self.stats.tunnels_opened}, "
                     f"failed {self.stats.failed}, refused {self.stats.refused}")
            last_total = now_total

    async def watch_budget(self) -> None:
        while True:
            self.refresh_budget()
            await asyncio.sleep(1)

    async def serve(self) -> None:
        server = await asyncio.start_server(self.handle, self.host, self.port, limit=64 * 1024)
        self.say(f"listening on {self.host}:{self.port}, cap {self.budget_mib:g} MiB/s "
                 f"(budget file {self.budget_file}), max tunnels {self.max_tunnels}")
        async with server:
            asyncio.create_task(self.report())
            asyncio.create_task(self.watch_budget())
            stop = asyncio.get_running_loop().create_future()
            for sig in (signal.SIGTERM, signal.SIGINT):
                with contextlib.suppress(NotImplementedError):
                    asyncio.get_running_loop().add_signal_handler(sig, stop.set_result, None)
            await stop
            self.say(f"stopped; {self.stats.total / 2**30:.2f} GiB forwarded")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--listen", default="127.0.0.1:18443")
    ap.add_argument("--budget-mib", type=float, default=30.0)
    ap.add_argument("--budget-file", default=None)
    ap.add_argument("--max-tunnels", type=int, default=64)
    ap.add_argument("--log", default=None, help="append status lines here (default: stdout)")
    ap.add_argument("--log-interval", type=float, default=30.0)
    args = ap.parse_args()
    log = open(args.log, "a") if args.log else sys.stdout
    asyncio.run(Proxy(args.listen, args.budget_mib, args.budget_file, args.max_tunnels, log,
                      args.log_interval).serve())


if __name__ == "__main__":
    main()
