import os
import re
import io
import json
import base64
import datetime as dt
from typing import Optional, Dict, Any

from flask import Flask, render_template, request, redirect, url_for, session, jsonify, flash
from werkzeug.utils import secure_filename

from dotenv import load_dotenv

import firebase_admin
from firebase_admin import credentials, auth as fb_auth, firestore

import requests

try:
    from openai import OpenAI
except Exception:
    OpenAI = None  # Will be None if package missing; endpoints will guard

# --------------------
# App and Config
# --------------------
load_dotenv()

app = Flask(__name__, static_folder="static", template_folder="templates")
app.secret_key = os.getenv("SECRET_KEY", "dev-secret-change-me")

FIREBASE_API_KEY = os.getenv("FIREBASE_API_KEY")
FIREBASE_PROJECT_ID = os.getenv("FIREBASE_PROJECT_ID")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Uploads directory
UPLOAD_DIR = os.path.join(app.static_folder, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Initialize Firebase Admin
if not firebase_admin._apps:
    service_account_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    service_account_json = os.getenv("FIREBASE_SERVICE_ACCOUNT_JSON")
    cred: Optional[credentials.Certificate] = None

    if service_account_json and service_account_json.strip():
        try:
            sa_dict = json.loads(service_account_json)
            cred = credentials.Certificate(sa_dict)
        except json.JSONDecodeError:
            pass

    if cred is None and service_account_path and os.path.exists(service_account_path):
        cred = credentials.Certificate(service_account_path)

    if cred is None:
        # Fallback to Application Default Credentials
        cred = credentials.ApplicationDefault()

    firebase_admin.initialize_app(cred, {
        "projectId": FIREBASE_PROJECT_ID,
    })

db = firestore.client()

# Initialize OpenAI client (if available)
openai_client = None
if OPENAI_API_KEY and OpenAI is not None:
    openai_client = OpenAI(api_key=OPENAI_API_KEY)

# --------------------
# Helpers
# --------------------

def login_required(view_func):
    from functools import wraps

    @wraps(view_func)
    def wrapper(*args, **kwargs):
        if "uid" not in session or "id_token" not in session:
            return redirect(url_for("login"))
        # Verify token freshness (best-effort)
        try:
            fb_auth.verify_id_token(session["id_token"])  # Raises if invalid/expired
        except Exception:
            session.clear()
            return redirect(url_for("login"))
        return view_func(*args, **kwargs)

    return wrapper


def get_user_doc_ref(uid: str):
    return db.collection("users").document(uid)


def ensure_monthly_reset(uid: str) -> None:
    """Reset monthly_total_grams when month changes. Per spec, reset on 1st; if missed, reset on next access in new month."""
    user_ref = get_user_doc_ref(uid)
    snap = user_ref.get()
    if not snap.exists:
        return
    data = snap.to_dict() or {}

    now = dt.datetime.utcnow()
    current_month = now.strftime("%Y-%m")
    last_reset_month = data.get("last_reset_month")

    if last_reset_month == current_month:
        return

    # Reset monthly for new month; total is already cumulative per-confirmation
    user_ref.update({
        "monthly_total_grams": 0,
        "last_reset_month": current_month,
        "updated_at": firestore.SERVER_TIMESTAMP,
    })


def calculate_reward_points_for_weight(weight_grams: int) -> int:
    # Every 50 grams => +5 points
    if weight_grams <= 0:
        return 0
    return (weight_grams // 50) * 5


_WEIGHT_RE = re.compile(r"(?i)(\d+[\.,]?\d*)\s*(kg|kilograms|g|grams)")


def parse_weight_text_to_grams(text: str) -> Optional[int]:
    """Parse weight text like '2.5 kg' or '500 g' to grams."""
    if not text:
        return None
    m = _WEIGHT_RE.search(text)
    if not m:
        return None
    num_str, unit = m.group(1), m.group(2).lower()
    try:
        value = float(num_str.replace(",", "."))
    except ValueError:
        return None
    if unit.startswith("kg"):
        grams = int(round(value * 1000))
    else:
        grams = int(round(value))
    if grams <= 0:
        return None
    return grams


def extract_weight_with_openai(image_b64: str) -> Dict[str, Any]:
    """Use OpenAI Vision-like capability to verify plastic presence and extract weight in grams.
    Returns dict: {is_plastic: bool, has_weight: bool, weight_grams: Optional[int], reason: str}
    """
    if openai_client is None:
        return {
            "is_plastic": False,
            "has_weight": False,
            "weight_grams": None,
            "reason": "OpenAI API not configured",
        }

    prompt = (
        "You are verifying a household plastic waste photo.\n"
        "1) Determine if the image contains plastic waste.\n"
        "2) Determine if a numeric weight is visible on a tag/label/board.\n"
        "3) Extract the weight and unit.\n"
        "Respond ONLY in compact JSON: {\"is_plastic\":bool, \"has_weight\":bool, \"weight\":\"<number> <unit>\", \"reason\":\"...\"}.\n"
        "If no visible numeric weight, set has_weight=false and weight=\"\"."
    )

    try:
        resp = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                        },
                    ],
                }
            ],
        )
        text = resp.choices[0].message.content.strip()
        # Best-effort to parse JSON
        try:
            data = json.loads(text)
        except Exception:
            # Try to extract JSON substring
            start = text.find("{")
            end = text.rfind("}")
            if start >= 0 and end > start:
                data = json.loads(text[start : end + 1])
            else:
                return {"is_plastic": False, "has_weight": False, "weight_grams": None, "reason": "Model response not parseable"}

        is_plastic = bool(data.get("is_plastic"))
        has_weight = bool(data.get("has_weight"))
        weight_str = str(data.get("weight") or "").strip()
        weight_grams = parse_weight_text_to_grams(weight_str) if has_weight else None
        return {
            "is_plastic": is_plastic,
            "has_weight": has_weight and (weight_grams is not None),
            "weight_grams": weight_grams,
            "reason": str(data.get("reason") or ""),
        }
    except Exception as e:
        return {
            "is_plastic": False,
            "has_weight": False,
            "weight_grams": None,
            "reason": f"OpenAI error: {e}",
        }


# --------------------
# Auth Routes
# --------------------
@app.route("/")
def index():
    if "uid" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "GET":
        return render_template("register.html")

    full_name = request.form.get("full_name", "").strip()
    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "")
    confirm_password = request.form.get("confirm_password", "")
    district = request.form.get("district", "").strip()
    location = request.form.get("location", "").strip()

    if not all([full_name, email, password, confirm_password, district, location]):
        flash("All fields are required.", "danger")
        return render_template("register.html"), 400

    if password != confirm_password:
        flash("Passwords do not match.", "danger")
        return render_template("register.html"), 400

    try:
        user_record = fb_auth.create_user(email=email, password=password, display_name=full_name)
        uid = user_record.uid
        # Create Firestore profile
        user_ref = get_user_doc_ref(uid)
        now = firestore.SERVER_TIMESTAMP
        user_ref.set({
            "full_name": full_name,
            "email": email,
            "district": district,
            "location": location,
            "total_collected_grams": 0,
            "monthly_total_grams": 0,
            "reward_points": 0,
            "last_reset_month": dt.datetime.utcnow().strftime("%Y-%m"),
            "created_at": now,
            "updated_at": now,
        })
    except Exception as e:
        flash(f"Registration failed: {e}", "danger")
        return render_template("register.html"), 400

    # Auto-login via Firebase Identity Toolkit
    if not FIREBASE_API_KEY:
        flash("Registered. Please login.", "success")
        return redirect(url_for("login"))

    try:
        resp = requests.post(
            f"https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword?key={FIREBASE_API_KEY}",
            json={"email": email, "password": password, "returnSecureToken": True},
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
        id_token = data["idToken"]
        uid = data["localId"]
        session["uid"] = uid
        session["email"] = email
        session["id_token"] = id_token
        return redirect(url_for("dashboard"))
    except Exception as e:
        flash("Registered. Please login.", "success")
        return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET":
        return render_template("login.html")

    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "")
    if not email or not password:
        flash("Email and password are required.", "danger")
        return render_template("login.html"), 400

    if not FIREBASE_API_KEY:
        flash("Server missing FIREBASE_API_KEY. Configure and retry.", "danger")
        return render_template("login.html"), 500

    try:
        resp = requests.post(
            f"https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword?key={FIREBASE_API_KEY}",
            json={"email": email, "password": password, "returnSecureToken": True},
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
        id_token = data["idToken"]
        uid = data["localId"]

        # Verify token server-side
        fb_auth.verify_id_token(id_token)

        session["uid"] = uid
        session["email"] = email
        session["id_token"] = id_token
        return redirect(url_for("dashboard"))
    except Exception as e:
        flash("Invalid credentials or server error.", "danger")
        return render_template("login.html"), 401


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# --------------------
# Dashboards
# --------------------
@app.route("/dashboard")
@login_required
def dashboard():
    uid = session["uid"]
    ensure_monthly_reset(uid)
    doc = get_user_doc_ref(uid).get().to_dict() or {}
    return render_template("dashboard.html", user=doc)


@app.route("/hometown")
@login_required
def hometown():
    uid = session["uid"]
    ensure_monthly_reset(uid)
    doc = get_user_doc_ref(uid).get().to_dict() or {}
    return render_template("hometown.html", user=doc)


@app.route("/collection")
@login_required
def collection():
    uid = session["uid"]
    ensure_monthly_reset(uid)
    doc = get_user_doc_ref(uid).get().to_dict() or {}
    return render_template("collection.html", user=doc)


@app.route("/river")
@login_required
def river():
    return render_template("river.html")


# --------------------
# API Endpoints
# --------------------
@app.route("/api/user_stats")
@login_required
def api_user_stats():
    doc = get_user_doc_ref(session["uid"]).get().to_dict() or {}
    return jsonify({
        "total_collected_grams": doc.get("total_collected_grams", 0),
        "monthly_total_grams": doc.get("monthly_total_grams", 0),
        "reward_points": doc.get("reward_points", 0),
        "full_name": doc.get("full_name"),
        "email": doc.get("email"),
        "district": doc.get("district"),
        "location": doc.get("location"),
    })


@app.route("/api/hometown/verify", methods=["POST"])
@login_required
def api_hometown_verify():
    if "plastic_image" not in request.files:
        return jsonify({"ok": False, "error": "No image uploaded"}), 400

    file = request.files["plastic_image"]
    if not file.filename:
        return jsonify({"ok": False, "error": "Invalid file"}), 400

    filename = secure_filename(file.filename)
    uid = session["uid"]
    user_upload_dir = os.path.join(UPLOAD_DIR, uid)
    os.makedirs(user_upload_dir, exist_ok=True)
    ts = dt.datetime.utcnow().strftime("%Y%m%dT%H%M%S%f")
    save_path = os.path.join(user_upload_dir, f"{ts}_{filename}")
    file.save(save_path)

    with open(save_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")

    result = extract_weight_with_openai(b64)
    if not result.get("is_plastic"):
        return jsonify({"ok": False, "error": "Image not recognized as plastic waste."}), 400

    if not result.get("has_weight") or not result.get("weight_grams"):
        return jsonify({"ok": False, "error": "Please include weight in the image for verification."}), 400

    weight_grams = int(result["weight_grams"])  # verified
    expected_points = calculate_reward_points_for_weight(weight_grams)

    # Create pending submission (await QR confirmation)
    db.collection("pending_submissions").add({
        "user_id": uid,
        "weight_grams": weight_grams,
        "image_path": os.path.relpath(save_path, app.root_path),
        "is_confirmed": False,
        "created_at": firestore.SERVER_TIMESTAMP,
        "source": "hometown",
    })

    return jsonify({"ok": True, "weight_grams": weight_grams, "expected_points": expected_points, "message": "Verified. Awaiting QR confirmation."})


@app.route("/api/confirm_qr_scan", methods=["POST"])
@login_required
def api_confirm_qr_scan():
    data = request.get_json(silent=True) or {}
    worker_code = (data.get("worker_code") or "").strip()
    if not worker_code:
        return jsonify({"ok": False, "error": "Missing worker QR code."}), 400

    uid = session["uid"]

    # Find latest pending submission
    pending_ref = db.collection("pending_submissions").where("user_id", "==", uid).where("is_confirmed", "==", False).order_by("created_at", direction=firestore.Query.DESCENDING).limit(1)
    pending = list(pending_ref.stream())
    if not pending:
        return jsonify({"ok": False, "error": "No pending submission to confirm."}), 400

    doc_snap = pending[0]
    doc_data = doc_snap.to_dict() or {}
    weight_grams = int(doc_data.get("weight_grams") or 0)
    points = calculate_reward_points_for_weight(weight_grams)

    # Update user totals upon QR confirmation
    get_user_doc_ref(uid).update({
        "total_collected_grams": firestore.Increment(weight_grams),
        "monthly_total_grams": firestore.Increment(weight_grams),
        "reward_points": firestore.Increment(points),
        "updated_at": firestore.SERVER_TIMESTAMP,
    })

    # Mark pending as confirmed
    doc_snap.reference.update({
        "is_confirmed": True,
        "confirmed_at": firestore.SERVER_TIMESTAMP,
        "confirmed_by_worker": worker_code,
    })

    return jsonify({"ok": True, "message": "Verified Collection Successful", "weight_grams": weight_grams, "earned_points": points})


@app.route("/api/collection/verify", methods=["POST"])
@login_required
def api_collection_verify():
    if "plastic_image" not in request.files:
        return jsonify({"ok": False, "error": "No image uploaded"}), 400

    file = request.files["plastic_image"]
    if not file.filename:
        return jsonify({"ok": False, "error": "Invalid file"}), 400

    filename = secure_filename(file.filename)
    uid = session["uid"]
    user_upload_dir = os.path.join(UPLOAD_DIR, uid)
    os.makedirs(user_upload_dir, exist_ok=True)
    ts = dt.datetime.utcnow().strftime("%Y%m%dT%H%M%S%f")
    save_path = os.path.join(user_upload_dir, f"bulk_{ts}_{filename}")
    file.save(save_path)

    with open(save_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")

    result = extract_weight_with_openai(b64)
    if not result.get("is_plastic"):
        return jsonify({"ok": False, "error": "Image not recognized as plastic waste."}), 400

    if not result.get("has_weight") or not result.get("weight_grams"):
        return jsonify({"ok": False, "error": "Upload image with visible weight"}), 400

    weight_grams = int(result["weight_grams"])
    if weight_grams < 5000:
        return jsonify({"ok": False, "error": "Bulk submissions must be > 5kg."}), 400

    # Return verified weight; client will show readonly and submit
    return jsonify({"ok": True, "weight_grams": weight_grams})


@app.route("/api/collection/submit", methods=["POST"])
@login_required
def api_collection_submit():
    data = request.get_json(silent=True) or {}
    weight_grams = int(data.get("weight_grams") or 0)
    if weight_grams <= 0:
        return jsonify({"ok": False, "error": "Missing or invalid weight."}), 400

    uid = session["uid"]
    user_doc = get_user_doc_ref(uid).get().to_dict() or {}

    expected_points = calculate_reward_points_for_weight(weight_grams)

    # Municipal notification (simulated)
    db.collection("municipal_notifications").add({
        "user_id": uid,
        "district": user_doc.get("district"),
        "location": user_doc.get("location"),
        "weight_grams": weight_grams,
        "timestamp": firestore.SERVER_TIMESTAMP,
        "status": "sent",
    })

    # Create pending for QR confirmation (bulk)
    db.collection("pending_submissions").add({
        "user_id": uid,
        "weight_grams": weight_grams,
        "is_confirmed": False,
        "created_at": firestore.SERVER_TIMESTAMP,
        "source": "bulk",
    })
    
    return jsonify({"ok": True, "message": "Verified and submitted successfully! Awaiting QR confirmation.", "expected_points": expected_points})


@app.route("/api/river/sites")
@login_required
def api_river_sites():
    # Seed defaults if empty
    sites_ref = db.collection("river_sites")
    existing = list(sites_ref.stream())
    if not existing:
        defaults = [
            {"id": "marina_beach", "name": "Marina Beach", "state": "Tamil Nadu", "district": "Chennai", "lat": 13.0500, "lng": 80.2824, "status": "high"},
            {"id": "besant_nagar_beach", "name": "Besant Nagar Beach", "state": "Tamil Nadu", "district": "Chennai", "lat": 13.0007, "lng": 80.2667, "status": "medium"},
            {"id": "mettur_dam", "name": "Mettur Dam", "state": "Tamil Nadu", "district": "Salem", "lat": 11.7990, "lng": 77.8000, "status": "low"},
            {"id": "adyar_river", "name": "Adyar River", "state": "Tamil Nadu", "district": "Chennai", "lat": 13.0072, "lng": 80.2573, "status": "medium"},
        ]
        for s in defaults:
            sites_ref.document(s["id"]).set({**s, "alert_sent": False, "updated_at": firestore.SERVER_TIMESTAMP})
        existing = list(sites_ref.stream())

    sites = []
    for doc in existing:
        d = doc.to_dict() or {}
        # Send municipal alert for high/medium if not already sent
        if d.get("status") in ("high", "medium") and not d.get("alert_sent"):
            # Create alert
            db.collection("municipal_alerts").add({
                "site_id": d.get("id"),
                "site_name": d.get("name"),
                "level": d.get("status"),
                "timestamp": firestore.SERVER_TIMESTAMP,
                "state": d.get("state"),
                "district": d.get("district"),
            })
            doc.reference.update({"alert_sent": True, "updated_at": firestore.SERVER_TIMESTAMP})
        sites.append({
            "id": d.get("id"),
            "name": d.get("name"),
            "state": d.get("state"),
            "district": d.get("district"),
            "lat": d.get("lat"),
            "lng": d.get("lng"),
            "status": d.get("status"),
        })

    return jsonify({"ok": True, "sites": sites})


@app.route("/api/river/alerts")
@login_required
def api_river_alerts():
    alerts_ref = db.collection("municipal_alerts").order_by("timestamp", direction=firestore.Query.DESCENDING).limit(20)
    alerts = []
    for a in alerts_ref.stream():
        d = a.to_dict() or {}
        alerts.append({
            "site_name": d.get("site_name"),
            "level": d.get("level"),
            "state": d.get("state"),
            "district": d.get("district"),
        })
    return jsonify({"ok": True, "alerts": alerts})


@app.route("/api/river/cleanup", methods=["POST"])
@login_required
def api_river_cleanup():
    data = request.get_json(silent=True) or {}
    site_id = data.get("site_id")
    if not site_id:
        return jsonify({"ok": False, "error": "Missing site_id"}), 400

    ref = db.collection("river_sites").document(site_id)
    if not ref.get().exists:
        return jsonify({"ok": False, "error": "Unknown site"}), 404

    ref.update({"status": "low", "updated_at": firestore.SERVER_TIMESTAMP})
    return jsonify({"ok": True})


# --------------------
# Main
# --------------------
if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=True)
