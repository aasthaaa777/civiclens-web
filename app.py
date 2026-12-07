"""CivicLens - neighbourhood issue reporting with duplicate matching and manager routing.
Run: pip install -r requirements.txt && python app.py"""
import os, math, sqlite3, uuid
from collections import Counter
from datetime import datetime
from functools import wraps
from flask import Flask, g, session, request, redirect, url_for, render_template, flash, abort, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
try:
    import cv2
except ImportError:
    cv2 = None

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change-me")
ROOT = app.root_path
os.makedirs(os.path.join(ROOT, "static", "uploads"), exist_ok=True)
DB = os.path.join(ROOT, "civiclens.db")

# category -> (responsible department, keywords for the text analyzer)
CATS = {
    "Pothole": ("Roads", "pothole crack road hole asphalt"),
    "Garbage": ("Sanitation", "garbage trash waste overflow dustbin litter"),
    "Streetlight": ("Electricity", "streetlight light lamp dark bulb"),
    "Water leak": ("Water", "water leak pipe burst"),
    "Damaged sidewalk": ("Roads", "sidewalk footpath pavement broken"),
    "Open drain": ("Drainage", "drain sewer manhole open"),
    "Fallen tree": ("Parks", "tree branch fallen"),
    "Illegal dumping": ("Sanitation", "dumping debris illegal"),
    "Damaged public infra": ("Public Works", "bench bus stop signboard damaged"),
}
DEPTS = sorted({v[0] for v in CATS.values()})
DANGER = "danger accident child deep burst injured urgent live wire flood blocked"
DUP_RADIUS_M, DUP_THRESHOLD, OVERDUE_DAYS = 100, 0.55, 7

SCHEMA = """
create table if not exists users(id integer primary key, name text, email text unique, pw text,
  role text default 'citizen', department text, lat real, lng real, radius_km real);
create table if not exists reports(id integer primary key, user_id int, manager_id int, category text,
  description text, latitude real, longitude real, image_url text, after_url text, phash text,
  severity int, status text, duplicate_of int, created_at text, address text);
create table if not exists ai_analysis(id integer primary key, report_id int, detected_category text,
  confidence real, severity int, summary text);
create table if not exists report_duplicates(report_id int, duplicate_report_id int, similarity_score real);
create table if not exists status_history(id integer primary key, report_id int, status text, changed_by int, timestamp text);
"""

def db():
    if "db" not in g:
        g.db = sqlite3.connect(DB); g.db.row_factory = sqlite3.Row
    return g.db

@app.teardown_appcontext
def close_db(_):
    d = g.pop("db", None)
    if d: d.close()

def now(): return datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")

def me():
    return db().execute("select * from users where id=?", (session["uid"],)).fetchone() if "uid" in session else None

@app.context_processor
def inject(): return dict(user=me(), CATS=CATS, DEPTS=DEPTS)

def need(*roles):
    def deco(f):
        @wraps(f)
        def w(*a, **k):
            u = me()
            if not u: return redirect(url_for("login"))
            if roles and u["role"] not in roles: abort(403)
            return f(*a, **k)
        return w
    return deco

# ---------- AI / matching ----------
def km(a, b, c, d):
    p = math.pi / 180
    x = math.sin((c - a) * p / 2) ** 2 + math.cos(a * p) * math.cos(c * p) * math.sin((d - b) * p / 2) ** 2
    return 12742 * math.asin(math.sqrt(x))

def phash(path):  # difference hash of the photo (OpenCV)
    if not cv2: return None
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None: return None
    r = cv2.resize(img, (9, 8))
    return "%016x" % int("".join("1" if b else "0" for b in (r[:, 1:] > r[:, :-1]).flatten()), 2)

def img_sim(a, b):
    if not a or not b: return 0.5  # neutral when no image signal
    return 1 - bin(int(a, 16) ^ int(b, 16)).count("1") / 64

def analyze(desc, chosen):  # text analyzer: swap for an LLM / image classifier later
    t = desc.lower()
    scores = {c: sum(w in t for w in kw.split()) for c, (_, kw) in CATS.items()}
    best = max(scores, key=scores.get)
    conf = min(1.0, scores[best] / 3) if scores[best] else 0.0
    sev = min(5, 2 + sum(w in t for w in DANGER.split()))
    note = f"Text suggests '{best}'." if conf and best != chosen else "Text consistent with chosen category."
    return (best if conf else chosen), conf, sev, note

def find_duplicate(lat, lng, cat, h):
    best, bs = None, 0
    for r in db().execute("select * from reports where category=? and duplicate_of is null and status!='completed'", (cat,)):
        d = km(lat, lng, r["latitude"], r["longitude"]) * 1000
        if d > DUP_RADIUS_M: continue
        s = 0.6 * (1 - d / DUP_RADIUS_M) + 0.4 * img_sim(h, r["phash"])
        if s > bs: best, bs = r, s
    return (best, bs) if bs >= DUP_THRESHOLD else (None, bs)

def pick_manager(cat, lat, lng):
    ms = db().execute("select * from users where role='manager' and department=?", (CATS[cat][0],)).fetchall()
    if not ms: return None
    ms.sort(key=lambda m: km(lat, lng, m["lat"] or 0, m["lng"] or 0))
    return ms[0]["id"]

def reputation(mid):  # passes = confirmed by citizen; fails = rejected fixes + overdue open tickets
    d = db()
    p = d.execute("select count(*) from reports where manager_id=? and status='completed' and duplicate_of is null", (mid,)).fetchone()[0]
    f = d.execute("select count(*) from status_history h join reports x on x.id=h.report_id where x.manager_id=? and h.status='reopened'", (mid,)).fetchone()[0]
    f += d.execute("select count(*) from reports where manager_id=? and duplicate_of is null and status in ('open','reopened') and created_at < datetime('now',?)", (mid, f"-{OVERDUE_DAYS} day")).fetchone()[0]
    return dict(passed=p, failed=f, score=round(100 * p / (p + f)) if p + f else None)

def set_status(rid, status, by):
    db().execute("update reports set status=? where id=?", (status, rid))
    db().execute("insert into status_history(report_id,status,changed_by,timestamp) values(?,?,?,?)", (rid, status, by, now()))

def save(f):
    name = uuid.uuid4().hex + os.path.splitext(f.filename)[1].lower()[:5]
    f.save(os.path.join(ROOT, "static", "uploads", name))
    return "uploads/" + name

# ---------- routes ----------
@app.route("/")
def index():
    rows = db().execute("select r.*,(select count(*) from reports x where x.duplicate_of=r.id) conf from reports r where duplicate_of is null order by id desc limit 30").fetchall()
    return render_template("index.html", rows=rows)

@app.route("/api/reports")
def api():
    rows = db().execute("select id,latitude,longitude,category,severity,status,(select count(*) from reports x where x.duplicate_of=r.id) conf from reports r where duplicate_of is null").fetchall()
    return jsonify([dict(r) for r in rows])

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        f = request.form; role = "manager" if f.get("role") == "manager" else "citizen"
        try:
            db().execute("insert into users(name,email,pw,role,department,lat,lng,radius_km) values(?,?,?,?,?,?,?,?)",
                (f["name"], f["email"].lower(), generate_password_hash(f["password"]), role,
                 f.get("department") if role == "manager" else None,
                 float(f["lat"]) if f.get("lat") else None, float(f["lng"]) if f.get("lng") else None,
                 float(f.get("radius") or 5)))
            db().commit(); flash("Registered. Please log in."); return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            flash("Email already registered.")
    return render_template("auth.html", mode="register")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        u = db().execute("select * from users where email=?", (request.form["email"].lower(),)).fetchone()
        if u and check_password_hash(u["pw"], request.form["password"]):
            session["uid"] = u["id"]; return redirect(url_for("index"))
        flash("Invalid credentials.")
    return render_template("auth.html", mode="login")

@app.route("/logout")
def logout(): session.clear(); return redirect(url_for("index"))

@app.route("/new", methods=["GET", "POST"])
@need("citizen")
def new():
    d = db(); u = me()
    if request.method == "POST":
        f, img = request.form, request.files.get("image")
        if not img or not img.filename or not f.get("lat"):
            flash("A photo and a map location are required."); return redirect(url_for("new"))
        path = save(img); lat, lng, cat = float(f["lat"]), float(f["lng"]), f["category"]
        h = phash(os.path.join(ROOT, "static", path))
        det, conf, sev, note = analyze(f["description"], cat)
        dup, score = find_duplicate(lat, lng, cat, h)
        mid = int(f["manager_id"]) if f.get("manager_id") else (dup["manager_id"] if dup else pick_manager(cat, lat, lng))
        cur = d.execute("insert into reports(user_id,manager_id,category,description,latitude,longitude,image_url,phash,severity,status,duplicate_of,created_at,address) values(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (u["id"], mid, cat, f["description"], lat, lng, path, h, sev, "open", dup["id"] if dup else None, now(), f.get("address", "").strip()))
        rid = cur.lastrowid
        d.execute("insert into ai_analysis(report_id,detected_category,confidence,severity,summary) values(?,?,?,?,?)", (rid, det, conf, sev, note))
        d.execute("insert into status_history(report_id,status,changed_by,timestamp) values(?,?,?,?)", (rid, "open", u["id"], now()))
        if dup:  # matched with an earlier report: verify it, bump priority, don't spam the manager
            d.execute("insert into report_duplicates values(?,?,?)", (dup["id"], rid, round(score, 2)))
            d.execute("update reports set severity=min(5,severity+1) where id=?", (dup["id"],))
            flash(f"Matched with report #{dup['id']} nearby (similarity {score:.0%}). Your report verifies it.")
            d.commit(); return redirect(url_for("view", rid=dup["id"]))
        d.commit()
        flash("Report filed" + ("" if mid else " (no manager for this department yet)") + "."); return redirect(url_for("view", rid=rid))
    ms = d.execute("select id,name,department from users where role='manager'").fetchall()
    return render_template("new.html", managers=ms)

@app.route("/r/<int:rid>")
def view(rid):
    d = db()
    r = d.execute("select r.*,u.name uname,m.name mname from reports r join users u on u.id=r.user_id left join users m on m.id=r.manager_id where r.id=?", (rid,)).fetchone() or abort(404)
    if r["duplicate_of"]: return redirect(url_for("view", rid=r["duplicate_of"]))
    return render_template("view.html", r=r,
        ai=d.execute("select * from ai_analysis where report_id=?", (rid,)).fetchone(),
        hist=d.execute("select * from status_history where report_id=? order by id", (rid,)).fetchall(),
        conf=d.execute("select count(*) from reports where duplicate_of=?", (rid,)).fetchone()[0],
        rep=reputation(r["manager_id"]) if r["manager_id"] else None)

@app.route("/r/<int:rid>/resolve", methods=["POST"])
@need("manager")
def resolve(rid):  # manager must post an 'after' photo
    u = me(); r = db().execute("select * from reports where id=? and manager_id=?", (rid, u["id"])).fetchone() or abort(404)
    img = request.files.get("image")
    if not img or not img.filename: flash("Upload an after-work photo."); return redirect(url_for("view", rid=rid))
    db().execute("update reports set after_url=? where id=?", (save(img), rid))
    set_status(rid, "awaiting_confirmation", u["id"]); db().commit()
    flash("Sent to the reporter for confirmation."); return redirect(url_for("view", rid=rid))

@app.route("/r/<int:rid>/confirm", methods=["POST"])
@need("citizen")
def confirm(rid):  # only the original reporter can close the ticket
    u = me(); db().execute("select 1 from reports where id=? and user_id=? and status='awaiting_confirmation'", (rid, u["id"])).fetchone() or abort(403)
    set_status(rid, "completed" if request.form.get("satisfied") == "yes" else "reopened", u["id"]); db().commit()
    return redirect(url_for("view", rid=rid))

@app.route("/dashboard")
@need("manager", "admin")
def dashboard():
    u = me(); q = "select r.*,(select count(*) from reports x where x.duplicate_of=r.id) conf from reports r where duplicate_of is null"; a = ()
    if u["role"] == "manager": q += " and manager_id=?"; a = (u["id"],)
    rows = db().execute(q + " order by severity desc, created_at", a).fetchall()
    return render_template("dashboard.html", rows=rows, st=Counter(r["status"] for r in rows),
        ct=Counter(r["category"] for r in rows), rep=reputation(u["id"]) if u["role"] == "manager" else None)

with app.app_context():
    db().executescript(SCHEMA)
    try: db().execute("alter table reports add column address text")  # upgrade older DBs
    except sqlite3.OperationalError: pass

if __name__ == "__main__":
    app.run(debug=True)
