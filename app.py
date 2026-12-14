"""
Flask backend for the Grammar Error Detection and Correction application.

Endpoints
    GET  /          -> web page (templates/index.html)
    POST /correct   -> {"text": "...", "mode": "hybrid|t5|rule"}  returns JSON results
    GET  /health    -> status, device and model information

Run:
    python app.py                 (default port 5000)
    python app.py --port 8000
"""

import argparse

from flask import Flask, request, jsonify, render_template

from gec_engine import GrammarChecker, MODES
from gec_engine.t5_model import MODEL_NAME

app = Flask(__name__)
checker = None          # loaded once in main(), the model is too big to load per request


@app.after_request
def add_cors_headers(response):
    # allows the frontend to be opened from a different port / file as well
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": MODEL_NAME,
                    "device": checker.device_info(), "modes": list(MODES)})


@app.route("/correct", methods=["POST", "OPTIONS"])
def correct():
    if request.method == "OPTIONS":
        return "", 204

    data = request.get_json(silent=True)
    if data is None or not isinstance(data, dict):
        return jsonify({"error": "Request body must be JSON, e.g. {\"text\": \"...\"}"}), 400

    text = data.get("text")
    mode = data.get("mode", "hybrid")
    try:
        result = checker.check_text(text, mode=mode)
    except ValueError as e:                     # validation errors
        return jsonify({"error": str(e)}), 400
    except Exception as e:                      # model / unexpected errors
        app.logger.exception("correction failed")
        return jsonify({"error": f"Internal error: {e}"}), 500
    return jsonify(result)


def main():
    global checker
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--no-model", action="store_true", help="rule based mode only")
    args = parser.parse_args()

    checker = GrammarChecker(use_model=not args.no_model)
    print(f"[GEC] running on {checker.device_info()}")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
