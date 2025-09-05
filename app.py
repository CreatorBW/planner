import io, os, math, re, hashlib
from datetime import date, timedelta
from dateutil import parser as dparser
import pandas as pd
from flask import Flask, render_template, request, session

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "dev-secret-change-me")

# -----------------------------
# Column candidates
# -----------------------------
EFFORT_COL_CANDIDATES = [
    "Est. Effort","Est Effort","Effort","Effort (Days)","Person Days","Days","Estimate","Max Effort"
]
AVAIL_COL_CANDIDATES = [
    "Available in Sociowatch","Available","Is Available?","Availability"
]
PRIORITY_COL_CANDIDATES = ["Priority","Prio"]
MODULE_COL_CANDIDATES   = ["Module","Area","Team","Stream","Phase"]
TASK_COL_CANDIDATES     = ["Task","Feature","Prototype Feature","Title","Name","Requirement","Item"]

# -----------------------------
# Helpers
# -----------------------------
def _hash_bytes(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()[:8]

def read_csv_text(raw_bytes: bytes) -> str:
    for enc in ["utf-8","utf-8-sig","cp1252","latin1"]:
        try:
            return raw_bytes.decode(enc)
        except Exception:
            continue
    raise ValueError("Unable to decode CSV with standard encodings.")

def load_df_from_session() -> pd.DataFrame:
    csv_text = session.get("csv_text")
    if not csv_text:
        raise ValueError("No CSV is loaded yet. Upload a CSV file.")
    return pd.read_csv(io.StringIO(csv_text))

def _pick_col(df, candidates, default=None):
    for c in candidates:
        if c in df.columns:
            return c
        for col in df.columns:
            if col.strip().lower() == c.strip().lower():
                return col
    return default

def normalize_available(val: str) -> str:
    if pd.isna(val): return ""
    s = str(val).strip().lower()
    if s in {"yes","y","true","1","available","exists","present"}:
        return "Yes"
    if s in {"partial","part","p","half","0.5","50%"}:
        return "Partial"
    if s in {"no","n","false","0","not","na",""}:
        return "No"
    # default: treat unknown as No but keep display
    return s.title()

def parse_effort_to_days(s: str, workdays_per_week: float = 5.0):
    """
    Robust parsing:
      - '3', '4-5', '2 weeks', '1-2 weeks', '6 days', '3-4 d', etc.
      - Ignores date strings like '2025-09-05'
      - Returns (days_float, warning_or_None)
    """
    if pd.isna(s):
        return 0.0, "empty"
    txt = str(s).strip().lower().replace("–","-").replace("—","-")
    if txt == "":
        return 0.0, "empty"

    # Prefer numbers next to unit keywords
    m_unit = re.search(r'(\d+(?:\.\d+)?)\s*(?:-\s*(\d+(?:\.\d+)?))?\s*(weeks?|wks?|days?|d)\b', txt)
    if m_unit:
        a = float(m_unit.group(1))
        b = float(m_unit.group(2)) if m_unit.group(2) else None
        val = (a + b)/2.0 if b is not None else a
        unit = m_unit.group(3)
        if unit.startswith("w"):
            return val * workdays_per_week, None
        else:
            return val, None

    # Pure number → days
    if re.fullmatch(r'\d+(?:\.\d+)?', txt):
        return float(txt), None

    # Pure numeric range → average days
    if re.fullmatch(r'\d+(?:\.\d+)?\s*-\s*\d+(?:\.\d+)?', txt):
        a, b = [float(x) for x in re.split(r'\s*-\s*', txt)]
        return (a + b) / 2.0, None

    # Likely not an effort field
    return 0.0, f"unparsed: '{s}'"

def business_workday_add(start: date, n_days: int) -> date:
    d = start
    step = 1 if n_days >= 0 else -1
    remaining = abs(n_days)
    while remaining > 0:
        d += timedelta(days=step)
        if d.weekday() < 5:
            remaining -= 1
    return d

def auto_normalize(df_raw: pd.DataFrame):
    df = df_raw.dropna(how="all", axis=1).copy()
    df.columns = [c.strip() for c in df.columns]
    df = df.dropna(how="all").reset_index(drop=True)

    effort_col   = _pick_col(df, EFFORT_COL_CANDIDATES) or "Est. Effort"
    avail_col    = _pick_col(df, AVAIL_COL_CANDIDATES)  or "Available"
    priority_col = _pick_col(df, PRIORITY_COL_CANDIDATES) or "Priority"
    module_col   = _pick_col(df, MODULE_COL_CANDIDATES) or "Module"
    task_col     = _pick_col(df, TASK_COL_CANDIDATES)

    if effort_col not in df.columns:   df[effort_col] = ""
    if avail_col not in df.columns:    df[avail_col]  = ""
    if priority_col not in df.columns: df[priority_col] = ""
    if module_col not in df.columns:   df[module_col] = ""

    if not task_col:
        # pick a likely descriptive column
        text_cols = [c for c in df.columns if df[c].dtype == object and c not in [effort_col, avail_col, priority_col, module_col]]
        task_col = text_cols[0] if text_cols else "Task"
        if task_col not in df.columns:
            df[task_col] = ""

    return df, dict(effort=effort_col, available=avail_col, priority=priority_col, module=module_col, task=task_col)

# -----------------------------
# Core compute
# -----------------------------
def compute_plan(
    df_in: pd.DataFrame,
    colmap,
    ftes: float = 3.0,
    workdays_per_week: float = 5.0,
    partial_factor: float = 0.5,
    start_date_str: str = None,
    prio_threshold: str|float|None = None,
    capex: float|None = None,
    opex_per_fte_per_month: float|None = None
):
    df = df_in.copy()
    ecol, acol, pcol, mcol, tcol = colmap["effort"], colmap["available"], colmap["priority"], colmap["module"], colmap["task"]

    # Normalize "Available"
    df[acol] = df[acol].apply(normalize_available)

    # Effort parsing
    parsed = df[ecol].apply(lambda v: parse_effort_to_days(v, workdays_per_week))
    df["effort_days"] = [x[0] for x in parsed]
    warnings = [f"Row {i+1}: {x[1]}" for i, x in enumerate(parsed) if x[1]]

    # Included? (Available + Priority cutoff)
    def _included(row):
        if row[acol] == "Yes":
            return False
        if prio_threshold not in (None, ""):
            try:
                thr = float(prio_threshold)
                p = str(row.get(pcol,"")).strip()
                if p != "":
                    pv = float(p)
                    return pv <= thr
                return True
            except Exception:
                return True
        return True
    df["included"] = df.apply(_included, axis=1)

    # Adjusted effort
    def _adj(row):
        base = float(row["effort_days"])
        if row[acol] == "Yes":     return 0.0
        if row[acol] == "Partial": return base * float(partial_factor)
        return base
    df["adjusted_days"] = df.apply(_adj, axis=1)

    # Sort for readability
    def _prio_num(x):
        try: return float(x)
        except: return math.inf
    df["_prio_num"] = df[pcol].apply(_prio_num)
    df = df.sort_values([mcol, "_prio_num", tcol], kind="stable").reset_index(drop=True)

    # Schedule (serial, Mon–Fri)
    start = dparser.parse(start_date_str).date() if start_date_str else date.today()
    durations, starts, ends = [], [], []
    cur_offset = 0
    for _, r in df.iterrows():
        dur = math.ceil((r["adjusted_days"] / float(ftes))) if r["included"] else 0
        durations.append(dur)
        if not r["included"] or dur == 0:
            starts.append("")
            ends.append("")
            continue
        s = business_workday_add(start, cur_offset)
        e = business_workday_add(s, dur)
        starts.append(s.isoformat()); ends.append(e.isoformat())
        cur_offset += dur

    df["duration_wd"] = durations
    df["start_date"]  = starts
    df["end_date"]    = ends

    # Summary
    total_adj_pd = float(df.loc[df["included"], "adjusted_days"].sum())
    duration_wd  = int(sum(durations))
    duration_wk  = (duration_wd / float(workdays_per_week)) if workdays_per_week else 0
    end_date     = business_workday_add(start, duration_wd).isoformat() if duration_wd else ""

    # Costs
    est_cost = None
    if opex_per_fte_per_month:
        opex_per_day_all = (float(opex_per_fte_per_month)/21.0)*float(ftes)
        est_cost = (float(capex or 0.0)) + (opex_per_day_all*duration_wd)

    zero_eff = int((df["effort_days"] == 0).sum())

    return {
        "df": df,
        "columns": dict(task=tcol, module=mcol, priority=pcol, available=acol, effort_text=ecol),
        "summary": dict(
            total_pd=round(total_adj_pd,2),
            ftes=float(ftes),
            duration_wd=int(duration_wd),
            duration_wk=round(duration_wk,2),
            start=str(start),
            end=end_date,
            est_cost=None if est_cost is None else round(est_cost,2),
            zero_eff_rows=zero_eff,
            warnings=warnings[:100],
        ),
    }

# -----------------------------
# Routes
# -----------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error  = None
    df_columns = []
    columns = None

    # Defaults for form
    defaults = dict(ftes=3, wdwk=5, pfac=0.5, sdate=date.today().isoformat(),
                    prio_thr="", capex="", opex="")

    try:
        if request.method == "POST":
            # A) Fresh upload always wins
            if "csvfile" in request.files and request.files["csvfile"].filename:
                file = request.files["csvfile"]
                raw = file.read()

                # Clear previous session state so we never use stale data
                session.clear()

                csv_text = read_csv_text(raw)
                session["csv_text"] = csv_text
                session["csv_name"] = file.filename
                session["csv_hash"] = _hash_bytes(raw)

                df_raw = pd.read_csv(io.StringIO(csv_text))
                df_norm, columns = auto_normalize(df_raw)
                df_columns = df_norm.columns.tolist()

            # B) Re-interpret using existing CSV in session with user mapping
            elif request.form.get("use_session") == "1":
                df_raw = load_df_from_session()
                df_columns = df_raw.columns.tolist()
                columns = dict(
                    task=request.form.get("map_task"),
                    module=request.form.get("map_module"),
                    priority=request.form.get("map_priority"),
                    available=request.form.get("map_available"),
                    effort=request.form.get("map_effort"),
                )
                # Fallback to auto-normalize if any mapping missing
                if not all(columns.values()):
                    df_norm, auto_map = auto_normalize(df_raw)
                    columns = auto_map
                else:
                    df_norm = df_raw.copy()
            else:
                raise ValueError("Please upload a CSV file.")

            # Collect knobs
            ftes = float(request.form.get("ftes", defaults["ftes"]))
            wdwk = float(request.form.get("wdwk", defaults["wdwk"]))
            pfac = float(request.form.get("pfac", defaults["pfac"]))
            sdate= request.form.get("sdate") or defaults["sdate"]
            thr  = request.form.get("prio_thr", defaults["prio_thr"])
            capex= request.form.get("capex", defaults["capex"])
            opex = request.form.get("opex",  defaults["opex"])

            # Compute
            plan = compute_plan(
                df_norm, columns,
                ftes=ftes, workdays_per_week=wdwk, partial_factor=pfac,
                start_date_str=sdate, prio_threshold=thr,
                capex=float(capex) if str(capex).strip()!="" else None,
                opex_per_fte_per_month=float(opex) if str(opex).strip()!="" else None
            )

            # Pre-serialize for template JS (clean Jinja→JS bridge)
            rows_json = plan["df"].to_dict(orient="records")
            cols_map  = plan["columns"]
            result = dict(plan=plan, rows_json=rows_json, cols_map=cols_map)

        # GET: render empty page
    except Exception as ex:
        error = str(ex)

    return render_template("index.html",
        result=result, error=error,
        df_columns=df_columns, columns=columns, defaults=defaults
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)), debug=True)
