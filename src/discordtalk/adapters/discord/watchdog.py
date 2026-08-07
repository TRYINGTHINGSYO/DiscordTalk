"""Receive-state watchdog independent of packet activity and Discord SDK details."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

HealthProbe = Callable[[], bool]
Recovery = Callable[[], Awaitable[None]]
DiagnosticSink = Callable[[str, dict[str, object]], None]


class ReceiveWatchdog:
    def __init__(
        self,
        *,
        is_healthy: HealthProbe,
        recover: Recovery,
        interval_s: float = 5.0,
        failure_threshold: int = 2,
        on_diagnostic: DiagnosticSink | None = None,
    ) -> None:
        self.is_healthy = is_healthy
        self.recover = recover
        self.interval_s = max(0.05, interval_s)
        self.failure_threshold = max(1, failure_threshold)
        self.on_diagnostic = on_diagnostic
        self._task: asyncio.Task[None] | None = None
        self._stopping = False
        self.recovery_count = 0

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._stopping = False
            self._task = asyncio.create_task(self._run(), name="discordtalk-receive-watchdog")

    async def stop(self) -> None:
        self._stopping = True
        task = self._task
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self._task = None

    async def check_once(self) -> bool:
        if self.is_healthy():
            return True
        await self.recover()
        self.recovery_count += 1
        if self.on_diagnostic is not None:
            self.on_diagnostic("receive_recovered", {"count": self.recovery_count})
        return self.is_healthy()

    async def _run(self) -> None:
        failures = 0
        while not self._stopping:
            await asyncio.sleep(self.interval_s)
            if self.is_healthy():
                failures = 0
                continue
            failures += 1
            if failures < self.failure_threshold:
                continue
            try:
                await self.check_once()
            except Exception as exc:  # noqa: BLE001 - retry on the next watchdog interval
                if self.on_diagnostic is not None:
                    self.on_diagnostic(
                        "receive_recovery_failed", {"error_type": type(exc).__name__}
                    )
            failures = 0
