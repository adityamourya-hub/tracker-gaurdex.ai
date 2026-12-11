"""FastAPI telemetry REST service and live operator HMI dashboard."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import asdict
from typing import Deque, Dict, List, Optional

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

from conveyor_vision.logging_utils import get_logger
from conveyor_vision.types import FrameResult

logger = get_logger(__name__)


class TelemetryStore:
    """Thread-safe ring buffer holding live conveyor metrics and count events."""

    def __init__(self, max_events: int = 200, detector_name: str = "unknown") -> None:
        """Initialize synchronized storage for latest frame telemetry and events.

        Protects concurrent pipeline writer and FastAPI HTTP reader threads
        using a lock and a bounded deque of recent count events, while recording
        active detector metadata and watchdog error counts.

        Args:
            max_events: Maximum number of recent ``CountEvent`` records retained.
            detector_name: Active detector backend class name for diagnostics.
        """
        logger.debug("Entering TelemetryStore.__init__: max_events=%d", max_events)
        self._lock = threading.Lock()
        self._detector_name = detector_name
        self._error_count = 0
        self._latest: Optional[Dict[str, object]] = None
        self._events: Deque[Dict[str, object]] = deque(maxlen=max_events)
        logger.debug("Exiting TelemetryStore.__init__: ready")

    def set_runtime_metadata(self, detector_name: str, error_count: int) -> None:
        """Update active detector backend label and cumulative error counter.

        Allows background capture loops to expose watchdog recovery counts and
        fallback detector state on health and telemetry endpoints.

        Args:
            detector_name: Concrete detector class name currently running.
            error_count: Total recoverable errors observed by the pipeline.

        Returns:
            None. Updates metadata fields under lock.
        """
        logger.debug("Entering TelemetryStore.set_runtime_metadata: detector=%s errors=%d", detector_name, error_count)
        with self._lock:
            self._detector_name = detector_name
            self._error_count = error_count
        logger.debug("Exiting TelemetryStore.set_runtime_metadata")

    def publish(self, result: FrameResult, error_count: Optional[int] = None) -> None:
        """Publish a newly processed ``FrameResult`` snapshot for HTTP consumers.

        Serializes live counts, active per-object speeds, independent belt speed,
        and pipeline state into lightweight dictionaries under lock.

        Args:
            result: ``FrameResult`` produced by ``ConveyorPipeline.process_frame``.
            error_count: Optional cumulative pipeline error count override.

        Returns:
            None. Updates internal snapshot and event buffer.
        """
        logger.debug("Entering TelemetryStore.publish: frame=%d", result.frame_idx)
        with self._lock:
            if error_count is not None:
                self._error_count = error_count
            err_total = self._error_count
            det_name = self._detector_name

        snapshot = {
            "frame_idx": result.frame_idx,
            "timestamp_s": round(result.timestamp_s, 3),
            "state": result.state.value,
            "cumulative_count": result.cumulative_count,
            "processing_ms": round(result.processing_ms, 2),
            "detector_backend": det_name,
            "error_count": err_total,
            "belt": {
                "speed_mps": round(result.belt_estimate.belt_speed_mps, 3),
                "dense_flow_mps": round(result.belt_estimate.dense_flow_mps, 3),
                "sparse_feature_mps": round(result.belt_estimate.sparse_feature_mps, 3),
                "is_stopped": result.belt_estimate.is_stopped,
                "confidence": round(result.belt_estimate.confidence, 3),
                "active_feature_count": result.belt_estimate.active_feature_count,
                "masked_fraction": round(result.belt_estimate.masked_fraction, 3),
            },
            "objects": [
                {
                    "track_id": tid,
                    "speed_mps": round(est.speed_mps, 3),
                    "raw_speed_mps": round(est.raw_speed_mps, 3),
                    "confidence": round(est.confidence, 3),
                    "world_xy_m": [round(est.world_xy_m[0], 3), round(est.world_xy_m[1], 3)],
                }
                for tid, est in sorted(result.object_speeds.items())
            ],
        }
        with self._lock:
            self._latest = snapshot
            for ev in result.new_count_events:
                self._events.appendleft(asdict(ev))
        logger.debug("Exiting TelemetryStore.publish: count=%d", result.cumulative_count)

    def get_latest(self) -> Dict[str, object]:
        """Retrieve the latest telemetry snapshot in a thread-safe manner.

        Returns an initialized idle payload if no video frames have been
        published to the store yet.

        Returns:
            Dictionary containing count, belt telemetry, and active object speeds.
        """
        logger.debug("Entering TelemetryStore.get_latest")
        with self._lock:
            payload = dict(self._latest) if self._latest is not None else {
                "frame_idx": 0,
                "timestamp_s": 0.0,
                "state": "IDLE",
                "cumulative_count": 0,
                "processing_ms": 0.0,
                "detector_backend": self._detector_name,
                "error_count": self._error_count,
                "belt": {"speed_mps": 0.0, "is_stopped": False, "confidence": 0.0},
                "objects": [],
            }
        logger.debug("Exiting TelemetryStore.get_latest: state=%s", payload.get("state"))
        return payload

    def get_events(self) -> List[Dict[str, object]]:
        """Retrieve recent object count events ordered newest-first.

        Acquires the store lock briefly to snapshot the internal bounded deque
        into a plain Python list for JSON serialization.

        Returns:
            List of serialized ``CountEvent`` dictionaries.
        """
        logger.debug("Entering TelemetryStore.get_events")
        with self._lock:
            items = list(self._events)
        logger.debug("Exiting TelemetryStore.get_events: count=%d", len(items))
        return items


def create_dashboard_app(store: TelemetryStore) -> FastAPI:
    """Create the FastAPI application serving live conveyor telemetry and HMI.

    Registers health, JSON telemetry, recent count-events, and an auto-refreshing
    browser HMI dashboard polling ``/metrics/latest`` and ``/metrics/events``.

    Args:
        store: Shared ``TelemetryStore`` populated by the running pipeline.

    Returns:
        Configured ``FastAPI`` application instance.
    """
    logger.debug("Entering create_dashboard_app")
    app = FastAPI(title="Conveyor Vision HMI", version="0.2.0")

    @app.get("/health")
    def health() -> JSONResponse:
        """Return service health status for readiness and watchdog probes.

        Provides an HTTP 200 JSON payload reporting pipeline state, active
        detector backend, and cumulative watchdog error count.

        Returns:
            JSONResponse with health status and runtime diagnostics.
        """
        logger.debug("Entering /health endpoint")
        latest = store.get_latest()
        resp = JSONResponse(
            {
                "status": "ok",
                "state": latest.get("state", "IDLE"),
                "detector_backend": latest.get("detector_backend", "unknown"),
                "error_count": latest.get("error_count", 0),
            }
        )
        logger.debug("Exiting /health endpoint")
        return resp

    @app.get("/metrics/latest")
    def metrics_latest() -> JSONResponse:
        """Return the most recent per-frame conveyor telemetry snapshot.

        Exposes live cumulative object count, active per-object speeds, and
        independent belt surface speed diagnostics as JSON.

        Returns:
            JSONResponse containing the latest telemetry dictionary.
        """
        logger.debug("Entering /metrics/latest endpoint")
        resp = JSONResponse(store.get_latest())
        logger.debug("Exiting /metrics/latest endpoint")
        return resp

    @app.get("/metrics/events")
    def metrics_events() -> JSONResponse:
        """Return recent counting events with crossing timestamps and speeds.

        Serves the newest-first list of ``CountEvent`` dictionaries recorded by
        the multi-zone directional counter.

        Returns:
            JSONResponse wrapping the list of count events.
        """
        logger.debug("Entering /metrics/events endpoint")
        resp = JSONResponse({"events": store.get_events()})
        logger.debug("Exiting /metrics/events endpoint")
        return resp

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> HTMLResponse:
        """Serve the single-page HTML/JS live operator HMI dashboard.

        Polls ``/metrics/latest`` and ``/metrics/events`` every 250 ms to display
        cumulative count, belt speed, active parcel speeds, and state alerts.

        Returns:
            HTMLResponse containing the interactive operator dashboard.
        """
        logger.debug("Entering / dashboard endpoint")
        html = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Conveyor Vision HMI</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #0f141c; color: #e8eef7; margin: 24px; }
  h1 { margin-top: 0; font-size: 22px; }
  .sub { color: #8fa3bf; font-size: 13px; margin-bottom: 16px; }
  .grid { display: grid; grid-template-columns: repeat(4, minmax(180px, 1fr)); gap: 14px; margin-bottom: 20px; }
  .card { background: #18212e; border: 1px solid #29364a; border-radius: 10px; padding: 16px; }
  .label { font-size: 12px; color: #8fa3bf; text-transform: uppercase; letter-spacing: 0.05em; }
  .value { font-size: 28px; font-weight: 700; margin-top: 6px; }
  table { width: 100%; border-collapse: collapse; background: #18212e; border-radius: 10px; overflow: hidden; margin-bottom: 18px; }
  th, td { padding: 10px 12px; border-bottom: 1px solid #263244; text-align: left; font-size: 14px; }
  th { color: #8fa3bf; font-size: 12px; text-transform: uppercase; }
</style>
</head>
<body>
  <h1>Real-Time Conveyor Vision HMI</h1>
  <div class="sub" id="meta">Detector: initializing...</div>
  <div class="grid">
    <div class="card"><div class="label">Object Count</div><div class="value" id="count">0</div></div>
    <div class="card"><div class="label">Belt Speed</div><div class="value" id="belt">0.00 m/s</div></div>
    <div class="card"><div class="label">Pipeline State</div><div class="value" id="state">IDLE</div></div>
    <div class="card"><div class="label">Latency</div><div class="value" id="latency">0.0 ms</div></div>
  </div>
  <h3>Active Tracked Objects</h3>
  <table><thead><tr><th>Track ID</th><th>Speed (m/s)</th><th>World (X, Y) m</th><th>Confidence</th></tr></thead><tbody id="objects"></tbody></table>
  <h3>Recent Count Events</h3>
  <table><thead><tr><th>Count #</th><th>Track ID</th><th>Time (s)</th><th>Crossing Speed (m/s)</th></tr></thead><tbody id="events"></tbody></table>
<script>
async function refresh() {
  const [mRes, eRes] = await Promise.all([fetch('/metrics/latest'), fetch('/metrics/events')]);
  const m = await mRes.json();
  const e = await eRes.json();
  document.getElementById('meta').textContent = `Detector: ${m.detector_backend || 'unknown'} | Watchdog Errors: ${m.error_count ?? 0}`;
  document.getElementById('count').textContent = m.cumulative_count ?? 0;
  document.getElementById('belt').textContent = ((m.belt && m.belt.speed_mps) || 0).toFixed(2) + ' m/s';
  document.getElementById('state').textContent = m.state || 'IDLE';
  document.getElementById('latency').textContent = ((m.processing_ms || 0)).toFixed(1) + ' ms';
  document.getElementById('objects').innerHTML = (m.objects || []).map(o =>
    `<tr><td>#${o.track_id}</td><td>${o.speed_mps.toFixed(2)}</td><td>(${o.world_xy_m[0].toFixed(2)}, ${o.world_xy_m[1].toFixed(2)})</td><td>${o.confidence.toFixed(2)}</td></tr>`
  ).join('');
  document.getElementById('events').innerHTML = (e.events || []).slice(0, 12).map(ev =>
    `<tr><td>${ev.cumulative_count}</td><td>#${ev.track_id}</td><td>${ev.timestamp_s.toFixed(2)}</td><td>${ev.speed_mps.toFixed(2)}</td></tr>`
  ).join('');
}
setInterval(refresh, 250);
refresh();
</script>
</body>
</html>"""
        resp = HTMLResponse(html)
        logger.debug("Exiting / dashboard endpoint")
        return resp

    logger.debug("Exiting create_dashboard_app: routes registered")
    return app
