"""Read-only smoke check of the mission console's same-origin service contracts."""
from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import re
from urllib.parse import urlsplit

SESSIONS = "simulation/compact/live-sessions/"
UUID = re.compile(r"[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}")
MAX_BYTES = 8 * 1024 * 1024


def require(condition):
    if not condition:
        raise ValueError("contract")


def reader(origin, token):
    url = urlsplit(origin)
    require(url.scheme in ("http", "https") and url.hostname and not url.username and "@" not in url.netloc)
    require(url.path in ("", "/") and not url.query and not url.fragment and "\\" not in origin)
    require(url.port != 0 and all(c.isprintable() and not c.isspace() for c in origin))
    headers = {"Accept": "application/json", "Cache-Control": "no-store"}
    if token is not None:
        require(url.scheme == "https" or url.hostname in ("localhost", "127.0.0.1", "::1"))
        require(token and token.isascii() and token.isprintable() and not any(c.isspace() for c in token))
        headers["Authorization"] = "Bearer " + token
    connection = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection

    def read(path):
        # Fixed origin, no environment proxies, redirects or credentials in query strings.
        client = connection(url.hostname, url.port, timeout=8)
        try:
            client.request("GET", "/v1/platform/" + path, headers=headers)
            response = client.getresponse()
            if response.status == 204 and path == SESSIONS + "current":
                return None  # The reference host has no active session.
            if response.status != 200:
                if response.status == 404 and path in ("diagnosis-plugins", SESSIONS + "current"):
                    raise Missing()
                raise BadStatus(response.status)
            require(response.headers.get_content_type() == "application/json")
            data = response.read(MAX_BYTES + 1)
            require(len(data) <= MAX_BYTES)
            return json.loads(data)
        finally:
            client.close()

    return read


class Missing(Exception):
    """An optional extension is absent."""


class BadStatus(Exception):
    """Keep only the numeric HTTP status, never the server's reason or body."""


def label(value):
    return isinstance(value, str) and value and value.strip() == value and value.isprintable()


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def count(value):
    return type(value) is int and 0 <= value < 2**53


def engines(data):
    rows = data["engines"]
    require(isinstance(rows, list))
    require(all(label(r["engine_id"]) and r["kind"] in ("rules", "llm")
                and type(r["available"]) is bool for r in rows))
    require(len({r["engine_id"] for r in rows}) == len(rows))
    return "PASS" if any(r["kind"] == "llm" and r["available"] for r in rows) else "NO_AVAILABLE_LLM"


def plugins(data):
    slots = data["slots"]
    require(data["profile"] == "R21" and isinstance(slots, list) and len(slots) == 4)
    require({s["id"] for s in slots} == {"source", "diagnosis", "knowledge", "analysis"})
    for stage in slots:
        options = stage["options"]
        require(label(stage["name"]) and isinstance(options, list))
        require(all(label(o["id"]) and label(o["name"]) and label(o["version"]) for o in options))
        ids = {o["id"] for o in options}
        require(len(ids) == len(options) and stage["default"] in ids)
    return "PASS"


def session(data):
    if data is None or data == "":
        return "NO_SESSION"
    require(UUID.fullmatch(data["live_session_id"]) and label(data["telemetry_session_id"]))
    require(data["status"] in ("starting", "running", "paused", "stopping", "stopped", "failed", "interrupted"))
    require(number(data["rate"]) and count(data["accepted_samples"]) and count(data["completed_windows"]))
    require(isinstance(data["windows"], list) and len(data["windows"]) == data["completed_windows"])
    return "SESSION_" + data["status"].upper() if data["status"] in ("failed", "interrupted") else "PASS"


def observations(data, live):
    require(all(data[k] == live[k] for k in ("live_session_id", "telemetry_session_id")))
    channels, samples = data["channels"], data["samples"]
    require(data["sample_interval_s"] == 2 and isinstance(channels, list) and isinstance(samples, list))
    require(all(label(c["key"]) and label(c["label"]) for c in channels))
    keys = {c["key"] for c in channels}
    require(len(keys) == len(channels))
    previous, measured = -1, False
    for sample in samples:
        seq, values = sample["seq"], sample["values"]
        require(count(seq) and seq > previous and number(sample["time_s"]) and sample["time_s"] == 2 * seq)
        require(isinstance(values, dict) and isinstance(sample.get("unavailable", {}), dict))
        previous = seq
        for key in keys.intersection(values):
            if values[key] is not None and not sample.get("unavailable", {}).get(key):
                require(number(values[key]))
                measured = True
    return "PASS" if measured else "NO_READINGS"


def episode(value):
    require(label(value) and len(value) <= 256)
    if UUID.fullmatch(value) or re.fullmatch(r"[\da-fA-F]{32}", value, flags=re.ASCII):
        return value.replace("-", "").lower()
    return value


def decision(row):
    result = row["formal_decision"]
    detected, ids = result["detected"], result["fault_candidate_ids"]
    require(detected is None or type(detected) is bool)
    require(isinstance(ids, list) and all(label(k) and len(k) <= 256 for k in ids))
    return detected, ids


def snapshot(live, read):
    windows = live["windows"]
    if not windows:
        return "NO_WINDOW"
    require(all(count(w["window_index"]) for w in windows))
    require({w["window_index"] for w in windows} == set(range(len(windows))))
    window = max(windows, key=lambda w: w["window_index"])
    index, job, digest = window["window_index"], window["job_id"], window["snapshot_sha256"]
    require(re.fullmatch(r"[A-Za-z0-9_-]{1,128}", job) and re.fullmatch(r"[0-9a-fA-F]{64}", digest))
    require(sum(w.get("snapshot_sha256") == digest for w in windows) == 1)
    start, stop = index * 512, 512 + index * 256
    require(stop <= live["accepted_samples"] and window.get("prefix_samples", stop) == stop)
    require(number(window.get("start_s", start)) and window.get("start_s", start) == start
            and window["end_s"] == (stop - 1) * 2)
    path = f"jobs/{job}/r21/snapshots"
    directory = read(path)
    require(isinstance(directory["snapshots"], list))
    matches = [r for r in directory["snapshots"] if r["snapshot_sha256"] == digest]
    require(len(matches) == 1)
    row = matches[0]
    detail = read(path + "/" + digest)
    require(detail["snapshot_sha256"] == digest)
    binding = detail["binding"]
    require(all(r.get("job_id", job) == job for r in (directory, row, row["binding"], detail, binding)))
    require(episode(binding["episode_id"]) == episode(live["telemetry_session_id"]))
    for b in (binding, row["binding"]):
        require(count(b["window_index"]) and b["window_index"] == index)
        require(number(b["start_s"]) and b["start_s"] == start and b["end_s"] == window["end_s"])
    for field in ("episode_id", "input_sha256", "context_sha256", "checkpoint_sha256", "release_config_sha256"):
        if field in row["binding"] or field in binding:
            require(row["binding"][field] == binding[field])
    formal = decision(detail)
    require(all(decision(r) == formal for r in (row, window) if "formal_decision" in r))
    return "PASS"


def inspect(read):
    result = {}

    def check(key, fn):
        try:
            result[key] = fn()
        except Missing:
            result[key] = "NOT_INSTALLED"
        except BadStatus as exc:
            result[key] = f"FAIL_HTTP_{exc.args[0]}"
        except (OSError, http.client.HTTPException):
            result[key] = "FAIL_CONNECTION"
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError, OverflowError):
            result[key] = "FAIL_CONTRACT"

    live = None

    def current():
        nonlocal live
        live = read(SESSIONS + "current")
        return session(live)

    check("model_catalog", lambda: engines(read("analysis-engines")))
    check("plugin_catalog", lambda: plugins(read("diagnosis-plugins")))
    check("live_session", current)
    if result["live_session"] in ("PASS", "SESSION_FAILED", "SESSION_INTERRUPTED"):
        path = SESSIONS + live["live_session_id"] + "/observations?limit=60"
        check("telemetry", lambda: observations(read(path), live))
        check("snapshot", lambda: snapshot(live, read))
    else:
        result.update(telemetry="SKIPPED", snapshot="SKIPPED")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", default="http://127.0.0.1:8081")
    parser.add_argument("--token-env", help="Name of an environment variable with a Bearer token")
    args = parser.parse_args(argv)
    try:
        token = os.environ[args.token_env] if args.token_env is not None else None
        read = reader(args.origin, token)
    except (KeyError, ValueError):
        print(json.dumps({"configuration": "FAIL_ORIGIN_OR_TOKEN"}))
        return 1
    result = inspect(read)
    print(json.dumps(result, indent=2))
    if any(status.startswith("FAIL_") for status in result.values()):
        return 1
    return 0 if set(result.values()) == {"PASS"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
