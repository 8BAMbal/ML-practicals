import json
import os
import uuid
from flask import Flask, render_template, request, redirect, url_for, flash, send_file, abort
from werkzeug.utils import secure_filename

import config
import database
from report import generate_report
from detectors.image_detector import analyze_image
from detectors.video_detector import analyze_video
from detectors.audio_detector import analyze_audio

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change-this-in-production")
app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH

for folder in (config.UPLOAD_DIR, config.REPORT_DIR, config.MODEL_DIR):
    os.makedirs(folder, exist_ok=True)
database.init_db()

ANALYZERS = {"image": analyze_image, "video": analyze_video, "audio": analyze_audio}


def detect_type(filename):
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    for media_type, extensions in config.ALLOWED.items():
        if ext in extensions:
            return media_type
    return None


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    file = request.files.get("media")
    if not file or file.filename == "":
        flash("Please choose a file first.")
        return redirect(url_for("index"))

    media_type = detect_type(file.filename)
    if media_type is None:
        flash("Unsupported file type. Use an image, video or audio file.")
        return redirect(url_for("index"))

    original = secure_filename(file.filename) or f"upload.{file.filename.rsplit('.', 1)[-1]}"
    path = os.path.join(config.UPLOAD_DIR, f"{uuid.uuid4().hex}_{original}")
    file.save(path)

    try:
        result = ANALYZERS[media_type](path)
    except FileNotFoundError as e:
        flash(str(e))
        return redirect(url_for("index"))
    except Exception as e:
        flash(f"Analysis failed: {e}")
        return redirect(url_for("index"))
    finally:
        if os.path.exists(path):
            os.remove(path)   # don't keep users' uploads

    scan_id = database.add_scan(original, media_type, result["label"], result["confidence"],
                                result["fake_probability"], json.dumps(result["details"]))
    return redirect(url_for("result", scan_id=scan_id))


@app.route("/result/<int:scan_id>")
def result(scan_id):
    scan = database.get_scan(scan_id)
    if scan is None:
        abort(404)
    return render_template("result.html", scan=scan, details=json.loads(scan["details"] or "{}"))


@app.route("/history")
def history():
    return render_template("history.html", scans=database.get_history())


@app.route("/report/<int:scan_id>")
def report(scan_id):
    scan = database.get_scan(scan_id)
    if scan is None:
        abort(404)
    out = os.path.join(config.REPORT_DIR, f"report_{scan_id}.pdf")
    generate_report(dict(scan), out)
    return send_file(out, as_attachment=True, download_name=f"RealityLens_Report_{scan_id}.pdf")


@app.route("/delete/<int:scan_id>", methods=["POST"])
def delete(scan_id):
    database.delete_scan(scan_id)
    flash("Scan deleted.")
    return redirect(url_for("history"))


@app.errorhandler(413)
def too_large(_):
    flash("File too large (limit is 100 MB).")
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(debug=True)