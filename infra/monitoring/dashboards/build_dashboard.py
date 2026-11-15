"""Generate infra/monitoring/dashboards/ticket-api.json (Grafana dashboard) so the panels stay consistent.

    python infra/monitoring/dashboards/build_dashboard.py
Metric names are defined in src/api/metrics.py.
"""
import json
from pathlib import Path

DS = {"type": "prometheus", "uid": "prometheus"}
PREDICT = 'job="ticket-api",path="/v1/predict"'
_next_id = 0


def target(expr, legend="", ref="A", **extra):
    return {"datasource": DS, "expr": expr, "legendFormat": legend, "refId": ref, **extra}


def panel(kind, title, x, y, w, h, targets, unit="short", description="", thresholds=None, minimum=None,
          maximum=None, options=None, extra_defaults=None):
    global _next_id
    _next_id += 1
    steps = [{"color": "green", "value": None}] + [{"color": c, "value": v} for v, c in (thresholds or [])]
    defaults = {"unit": unit, "thresholds": {"mode": "absolute", "steps": steps}}
    if minimum is not None:
        defaults["min"] = minimum
    if maximum is not None:
        defaults["max"] = maximum
    extra = dict(extra_defaults or {})
    custom = extra.pop("custom", {})
    defaults.update(extra)
    if kind == "timeseries" and thresholds:
        custom = {"thresholdsStyle": {"mode": "line"}, "fillOpacity": 8, "lineWidth": 2, **custom}
    if custom:
        defaults["custom"] = custom
    return {"id": _next_id, "type": kind, "title": title, "description": description, "datasource": DS,
            "gridPos": {"x": x, "y": y, "w": w, "h": h}, "targets": targets,
            "fieldConfig": {"defaults": defaults, "overrides": []}, "options": options or {}}


def row(title, y):
    global _next_id
    _next_id += 1
    return {"id": _next_id, "type": "row", "title": title, "collapsed": False, "gridPos": {"x": 0, "y": y, "w": 24, "h": 1}, "panels": []}


panels = [
    row("Traffic and reliability", 0),
    panel("timeseries", "Predict requests per second", 0, 1, 6, 8,
          [target(f'sum by (service) (rate(ticket_api_requests_total{{{PREDICT}}}[1m]))', "{{service}}")], unit="reqps",
          description="POST /v1/predict. 'ticket-classifier' is stable, 'ticket-classifier-canary' is the canary."),
    panel("timeseries", "Error ratio (5xx)", 6, 1, 6, 8,
          [target(f'(sum by (service) (rate(ticket_api_requests_total{{{PREDICT},status=~"5.."}}[5m])) or sum by (service) (rate(ticket_api_requests_total{{{PREDICT}}}[5m])) * 0) / sum by (service) (rate(ticket_api_requests_total{{{PREDICT}}}[5m]))', "{{service}}")],
          unit="percentunit", minimum=0, thresholds=[(0.05, "red")], extra_defaults={"custom": {"axisSoftMax": 0.1}},
          description="Alert TicketApiHighErrorRate fires above 5% for 5 minutes. A service with traffic but no failures shows 0 (the `or ... * 0` part), not 'No data'."),
    panel("timeseries", "Server time per message (mean)", 12, 1, 6, 8,
          [target('sum by (service) (rate(ticket_api_request_duration_seconds_sum{job="ticket-api",path="/v1/predict"}[5m])) / sum by (service) (rate(ticket_api_prediction_confidence_count{job="ticket-api"}[5m]))', "{{service}}")],
          unit="s", minimum=0, thresholds=[(0.05, "red")],
          description="Request time divided by messages handled. The red line is the 50 ms limit the model promotion gate uses (per message). Alert TicketApiSlowPredictions fires above it for 10 minutes. Normal is about 14 ms."),
    panel("timeseries", "Request latency p50 / p95 / p99", 18, 1, 6, 8,
          [target(f'histogram_quantile(0.50, sum by (service, le) (rate(ticket_api_request_duration_seconds_bucket{{{PREDICT}}}[5m])))', "p50 {{service}}", "A"),
           target(f'histogram_quantile(0.95, sum by (service, le) (rate(ticket_api_request_duration_seconds_bucket{{{PREDICT}}}[5m])))', "p95 {{service}}", "B"),
           target(f'histogram_quantile(0.99, sum by (service, le) (rate(ticket_api_request_duration_seconds_bucket{{{PREDICT}}}[5m])))', "p99 {{service}}", "C")],
          unit="s", minimum=0,
          description="Whole-request time, estimated from histogram buckets. It grows with the number of messages in a request (up to 64), so it has no fixed limit; use the per-message panel for the SLO."),
    row("Resources (serving containers)", 9),
    panel("timeseries", "CPU used (cores)", 0, 10, 8, 7,
          [target('sum by (pod) (rate(container_cpu_usage_seconds_total{namespace="serving",container="kserve-container"}[2m]))', "{{pod}}")],
          unit="short", minimum=0, thresholds=[(1, "red")], description="The CPU limit is 1 core (red line)."),
    panel("timeseries", "Memory working set", 8, 10, 8, 7,
          [target('sum by (pod) (container_memory_working_set_bytes{namespace="serving",container="kserve-container"})', "{{pod}}")],
          unit="bytes", minimum=0, thresholds=[(805306368, "red")], description="The memory limit is 768 MiB (red line); above it the pod is OOM-killed."),
    panel("timeseries", "CPU throttling", 16, 10, 8, 7,
          [target('sum by (pod) (rate(container_cpu_cfs_throttled_periods_total{namespace="serving",container="kserve-container"}[2m])) / sum by (pod) (rate(container_cpu_cfs_periods_total{namespace="serving",container="kserve-container"}[2m]))', "{{pod}}")],
          unit="percentunit", minimum=0, maximum=1, description="Share of scheduling periods in which the pod hit its CPU limit. High values mean added latency."),
    row("Model health", 17),
    panel("timeseries", "Human-review rate", 0, 18, 8, 8,
          [target('sum by (service) (rate(ticket_api_human_review_total{job="ticket-api"}[5m])) / sum by (service) (rate(ticket_api_predictions_total{job="ticket-api"}[5m]))', "{{service}}")],
          unit="percentunit", minimum=0, maximum=1, thresholds=[(0.25, "red")],
          description="Share of predictions below the confidence threshold (0.5). Normal is about 10% on test data; alert above 25% for 10 minutes."),
    panel("heatmap", "Prediction confidence over time", 8, 18, 8, 8,
          [target('sum by (le) (increase(ticket_api_prediction_confidence_bucket{job="ticket-api"}[1m]))', "{{le}}", format="heatmap")],
          description="Each column is one minute; rows are confidence buckets. A healthy model sits in the 0.8 to 0.95 rows. Mass moving down means inputs or the model changed.",
          options={"calculate": False, "yAxis": {"unit": "short"}, "cellGap": 1, "color": {"scheme": "Oranges", "mode": "scheme"}}),
    panel("timeseries", "Median confidence by model version", 16, 18, 8, 8,
          [target('histogram_quantile(0.5, sum by (model_version, le) (rate(ticket_api_prediction_confidence_bucket{job="ticket-api"}[5m])))', "v{{model_version}}")],
          unit="percentunit", minimum=0, maximum=1, description="Compare the canary's version with stable's: a lower median means the canary is less sure."),
    panel("bargauge", "Top predicted intents (selected range)", 0, 26, 8, 8,
          [target('topk(8, sum by (intent) (increase(ticket_api_predictions_total{job="ticket-api"}[$__range])))', "{{intent}}", instant=True)],
          description="A sudden change in the mix of intents is an early sign of a topic shift.",
          options={"orientation": "horizontal", "displayMode": "gradient", "showUnfilled": True}),
    panel("timeseries", "Input length (characters) p50 / p95", 8, 26, 8, 8,
          [target('histogram_quantile(0.5, sum by (le) (rate(ticket_api_input_chars_bucket{job="ticket-api"}[5m])))', "p50", "A"),
           target('histogram_quantile(0.95, sum by (le) (rate(ticket_api_input_chars_bucket{job="ticket-api"}[5m])))', "p95", "B")],
          unit="short", minimum=0, description="Only the length of messages is recorded, never their text."),
    panel("table", "Pods and loaded model version", 16, 26, 8, 8,
          [target('up{job="ticket-api"}', "", "A", instant=True, format="table"),
           target('ticket_api_model_version_info{job="ticket-api"}', "", "B", instant=True, format="table")],
          description="up = 1 when Prometheus can scrape the pod. 'version' is the model it has loaded.",
          options={"showHeader": True},
          ),
]
panels[-1]["transformations"] = [
    {"id": "joinByField", "options": {"byField": "pod", "mode": "outer"}},
    {"id": "organize", "options": {"includeByName": {"pod": True, "service 1": True, "Value #A": True, "version": True},
                                    "renameByName": {"service 1": "service", "Value #A": "up"}}},
]

dashboard = {"uid": "ticket-api", "title": "Ticket API", "tags": ["ticket-triage", "serving"], "timezone": "browser",
             "schemaVersion": 39, "version": 1, "editable": True, "refresh": "10s",
             "time": {"from": "now-30m", "to": "now"}, "panels": panels,
             "annotations": {"list": []}, "templating": {"list": []}}
out = Path(__file__).with_name("ticket-api.json")
out.write_text(json.dumps(dashboard, indent=2))
print(f"wrote {out} ({len(panels)} panels)")
