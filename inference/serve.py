#!/usr/bin/env python3
"""Resident PhotoGuider server for the web app: one Session, many requests.

    envs/main/venv/bin/python inference/serve.py

Reads one JSON request per line on stdin and runs it with a Session kept across requests, so the
extractor workers load their models once (the explainer still runs per request). Pipeline output
goes to stdout as it is produced; each request ends with one line
``@@ACK@@{"ok": true, "result": <result.json>}`` or ``@@ACK@@{"ok": false, "error": <text>}``.
The server prints ``@@READY@@`` once its models are loaded, and ``@@PARTIAL@@{"result": <result.json>}``
when a request's crop is on disk but its explanation is still being written.

    {"image": "photo.jpg", "aspect": "16:9" | null, "mode": "fast", "explain": true, "out": "output/photo"}
    {"pano": "panorama.jpg", "mode": "fast", "explain": true, "hdr": "auto", "out": "output/pano"}
"""
import json
import os
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[0] / "PanoCropping" / "scripts")]
from photoguider import crop_image, Session  # noqa: E402
import run_pano  # noqa: E402

ACK = "@@ACK@@"


def handle(req, session):
    """Run one request; the response dict for its ACK line. Bad inputs (SystemExit from the pipeline)
    and failures inside one request are reported here and never end the server."""
    try:
        if "image" in req:
            crop_image(req["image"], req.get("aspect"), req["mode"], req["explain"], req["out"], session=session)
        else:
            run_pano.run(req["pano"], req["mode"], req["explain"], req["out"], hdr_path=req.get("hdr"), session=session)
        return {"ok": True, "result": str(Path(req["out"]).resolve() / "result.json")}
    except (Exception, SystemExit) as exc:
        return {"ok": False, "error": str(exc) or traceback.format_exc()[-1500:]}


READY = "@@READY@@"


def main():
    sys.stdout.reconfigure(line_buffering=True)
    # One server and one session answer every browser of the web app. The identical-request result cache is
    # enabled only when the app says it is private (loopback host, no public share link): never across users.
    import photoguider
    import infer
    photoguider.SESSION_CACHE = os.environ.get("PHOTOGUIDER_SESSION_CACHE") == "1"
    infer.SALIENCY_CACHE = photoguider.SESSION_CACHE       # cross-request map reuse only in a private app
    session = Session(verbose=True)
    try:
        # the first request then pays no model loading; the extractor workers (separate processes) and the
        # saliency models (this process) load at the same time
        from concurrent.futures import ThreadPoolExecutor
        import feat_saliency
        with ThreadPoolExecutor(max_workers=1) as tp:      # its exit waits for the warm-up, whatever happens
            warm = tp.submit(session.pool.warm)
            feat_saliency.warm()
        warm.result()                           # a worker start-up error surfaces before READY
        import gc
        gc.freeze()     # this process lives for the server: the loaded libraries, ranker, tables and saliency models
        #                 are permanent, so later collections (the saliency step's gc.collect) scan only what requests
        #                 create
        print(READY, flush=True)
        for line in sys.stdin:
            if not line.strip():
                continue
            try:
                resp = handle(json.loads(line), session)
            except (Exception, SystemExit) as exc:   # malformed request line
                resp = {"ok": False, "error": f"bad request: {exc}"}
            print(ACK + json.dumps(resp), flush=True)
    finally:
        session.close()


if __name__ == "__main__":
    main()
