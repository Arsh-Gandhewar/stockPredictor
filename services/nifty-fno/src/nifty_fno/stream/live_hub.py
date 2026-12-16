"""Live stream manager with auto-reconnect, out-of-order handling, dedup, and stale checks."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Awaitable, Callable, Optional

from nifty_fno.models.time_contracts import IST, ensure_ist


@dataclass
class TickValidationResult:
    accepted: bool
    reason: str
    is_duplicate: bool = False
    is_out_of_order: bool = False
    is_stale: bool = False


@dataclass
class StreamHealthMetrics:
    provider: str
    is_demo: bool
    connection_state: str = "DISCONNECTED"
    reconnect_count: int = 0
    total_events_received: int = 0
    accepted_events: int = 0
    duplicates_suppressed: int = 0
    out_of_order_events: int = 0
    stale_quotes_detected: int = 0
    missing_gaps_detected: int = 0
    last_event_time_ist: Optional[datetime] = None
    last_known_at_ist: Optional[datetime] = None
    last_error: Optional[str] = None
    limitations: list[str] = field(default_factory=list)


class LiveStreamManager:
    """Validates incoming live ticks (dedup, out-of-order, staleness) and handles reconnects."""

    def __init__(
        self,
        *,
        provider: str,
        is_demo: bool,
        stale_threshold_sec: float = 15.0,
    ) -> None:
        self.stale_threshold_sec = stale_threshold_sec
        self.metrics = StreamHealthMetrics(
            provider=provider,
            is_demo=is_demo,
            limitations=(
                ["DEMO_MODE: Simulated quotes only — not real exchange feed."] if is_demo else []
            ),
        )
        self._last_seen_event_by_key: dict[str, datetime] = {}
        self._seen_exact_keys: set[tuple[str, datetime]] = set()

    def process_tick(
        self,
        *,
        symbol_key: str,
        event_time: datetime,
        known_at: datetime,
    ) -> TickValidationResult:
        ev = ensure_ist(event_time)
        kn = ensure_ist(known_at)
        self.metrics.total_events_received += 1

        if kn < ev:
            return TickValidationResult(accepted=False, reason="LOOKAHEAD_KNOWN_BEFORE_EVENT")

        exact_key = (symbol_key, ev)
        if exact_key in self._seen_exact_keys:
            self.metrics.duplicates_suppressed += 1
            return TickValidationResult(
                accepted=False, reason="DUPLICATE_EVENT", is_duplicate=True
            )

        is_ooo = False
        prev_ev = self._last_seen_event_by_key.get(symbol_key)
        if prev_ev is not None:
            if ev < prev_ev:
                is_ooo = True
                self.metrics.out_of_order_events += 1
            elif (ev - prev_ev).total_seconds() > 65.0:
                self.metrics.missing_gaps_detected += 1

        is_stale = (kn - ev).total_seconds() > self.stale_threshold_sec
        if is_stale:
            self.metrics.stale_quotes_detected += 1

        self._seen_exact_keys.add(exact_key)
        if prev_ev is None or ev > prev_ev:
            self._last_seen_event_by_key[symbol_key] = ev

        self.metrics.accepted_events += 1
        self.metrics.last_event_time_ist = ev
        self.metrics.last_known_at_ist = kn
        self.metrics.connection_state = "CONNECTED"
        return TickValidationResult(
            accepted=not is_stale,
            reason="STALE_QUOTE" if is_stale else ("OUT_OF_ORDER_BUFFERED" if is_ooo else "OK"),
            is_out_of_order=is_ooo,
            is_stale=is_stale,
        )

    async def run_with_reconnect(
        self,
        connect_once: Callable[[], Awaitable[None]],
        *,
        max_attempts: int = 3,
        base_backoff_sec: float = 0.5,
        sleep_fn: Optional[Callable[[float], Awaitable[None]]] = None,
    ) -> None:
        """Execute a stream loop with bounded exponential-backoff reconnect tracking."""
        import asyncio

        sleeper = sleep_fn or asyncio.sleep
        for attempt in range(max_attempts):
            try:
                self.metrics.connection_state = "CONNECTED"
                await connect_once()
                return
            except Exception as exc:
                self.metrics.connection_state = "RECONNECTING"
                self.metrics.reconnect_count += 1
                self.metrics.last_error = f"{type(exc).__name__}: {exc}"
                if attempt + 1 < max_attempts:
                    await sleeper(base_backoff_sec * (2**attempt))
        self.metrics.connection_state = "DISCONNECTED"
