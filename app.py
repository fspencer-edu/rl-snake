from flask import Flask, jsonify, render_template
import os
import json

app = Flask(__name__)
DATA_DIR = "data"
METRICS_PATH = os.path.join(DATA_DIR, "metrics.json")
STATE_PATH = os.path.join(DATA_DIR, "latest_state.json")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/metrics")
def api_metrics():
    if not os.path.exists(METRICS_PATH):
        return jsonify([])
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return jsonify(json.load(f))


@app.route("/api/state")
def api_state():
    if not os.path.exists(STATE_PATH):
        return jsonify({})
    with open(STATE_PATH, "r", encoding="utf-8") as f:
        return jsonify(json.load(f))


if __name__ == "__main__":
    app.run(debug=True)