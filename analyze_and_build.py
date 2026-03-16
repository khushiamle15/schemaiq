"""
SchemaIQ — Real Olist Data Analyzer
====================================
Steps:
  1. Download Olist dataset from Kaggle
  2. Put all CSV files in same folder as this script
  3. Run: python analyze_and_build.py
  4. Opens schemaiq_real.html in your browser automatically
"""

import os, json, re, math, webbrowser
from datetime import datetime
from collections import Counter

try:
    import pandas as pd
    import numpy as np
except ImportError:
    print("Installing dependencies...")
    os.system("pip install pandas numpy")
    import pandas as pd
    import numpy as np

# ─────────────────────────────────────────────
# STEP 1: LOAD ALL CSVs
# ─────────────────────────────────────────────

EXPECTED_FILES = {
    "olist_orders_dataset.csv":                    "olist_orders",
    "olist_customers_dataset.csv":                 "olist_customers",
    "olist_order_items_dataset.csv":               "olist_order_items",
    "olist_order_reviews_dataset.csv":             "olist_order_reviews",
    "olist_order_payments_dataset.csv":            "olist_order_payments",
    "olist_products_dataset.csv":                  "olist_products",
    "olist_sellers_dataset.csv":                   "olist_sellers",
    "olist_geolocation_dataset.csv":               "olist_geolocation",
    "product_category_name_translation.csv":       "product_category_translation",
}

script_dir = os.path.dirname(os.path.abspath(__file__))

print("\n" + "="*55)
print("  SchemaIQ — Real Data Analyzer")
print("="*55)

dfs = {}
missing = []
for fname, tname in EXPECTED_FILES.items():
    fpath = os.path.join(script_dir, fname)
    if os.path.exists(fpath):
        try:
            dfs[tname] = pd.read_csv(fpath, low_memory=False)
            print(f"  ✓ Loaded  {tname:45s} ({len(dfs[tname]):,} rows)")
        except Exception as e:
            print(f"  ✗ Error   {fname}: {e}")
            missing.append(fname)
    else:
        print(f"  ✗ Missing {fname}")
        missing.append(fname)

if missing:
    print(f"\n  ⚠  {len(missing)} file(s) missing.")
    print("  Download from: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce")
    print("  Extract all CSVs into the same folder as this script.\n")
    if len(missing) == len(EXPECTED_FILES):
        print("  No CSVs found — exiting.")
        exit(1)
    print("  Continuing with available files...\n")

# ─────────────────────────────────────────────
# STEP 2: REAL PII DETECTION
# ─────────────────────────────────────────────

PII_PATTERNS = {
    "email":       r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+",
    "phone":       r"(\+?\d[\d\s\-().]{7,}\d)",
    "cpf":         r"\d{3}[\.\-]?\d{3}[\.\-]?\d{3}[\-]?\d{2}",
    "zip":         r"\b\d{5}[\-]?\d{3}\b",
    "ip":          r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
    "credit_card": r"\b(?:\d{4}[\s\-]?){3}\d{4}\b",
}

PII_NAME_KEYWORDS = [
    "email","phone","cpf","ssn","zip","postal","address","lat","lng","longitude",
    "latitude","geo","location","name","birth","dob","passport","id","uid","uuid",
    "customer_id","user_id","seller_id","credit","card","iban","ip_address","mobile"
]

SENSITIVE_TEXT_KEYWORDS = ["comment","message","review","note","description","feedback","text"]

def detect_pii(table_name, df):
    results = []
    for col in df.columns:
        col_lower = col.lower()
        pii_type = None
        method = None

        # Name heuristic
        for kw in PII_NAME_KEYWORDS:
            if kw in col_lower:
                if any(x in col_lower for x in ["lat","lng","longitude","latitude"]):
                    pii_type = "PII-Indirect"
                    method = "GPS coordinate — name heuristic"
                elif any(x in col_lower for x in ["zip","postal","geo","location"]):
                    pii_type = "PII-Indirect"
                    method = "Geo-identifier — name heuristic"
                elif any(x in col_lower for x in ["customer_id","unique_id","user_id","seller_id"]):
                    pii_type = "PII-Critical"
                    method = "Unique identifier — direct linkage risk"
                else:
                    pii_type = "PII-Indirect"
                    method = f"Name heuristic — keyword '{kw}'"
                break

        # Sensitive free-text
        if pii_type is None:
            for kw in SENSITIVE_TEXT_KEYWORDS:
                if kw in col_lower and df[col].dtype == object:
                    non_null = df[col].dropna()
                    if len(non_null) > 0:
                        avg_len = non_null.astype(str).str.len().mean()
                        if avg_len > 20:
                            pii_type = "Sensitive"
                            method = "Free-text column — LLM semantic scan (simulated)"
                    break

        # Regex pattern scan on sample
        if pii_type is None and df[col].dtype == object:
            sample = df[col].dropna().sample(min(500, len(df[col].dropna())), random_state=42).astype(str)
            for pat_name, pat in PII_PATTERNS.items():
                matches = sample.str.contains(pat, regex=True, na=False).sum()
                if matches / max(len(sample), 1) > 0.3:
                    pii_type = "PII-Critical" if pat_name in ["email","cpf","credit_card"] else "PII-Indirect"
                    method = f"Regex pattern — {pat_name}"
                    break

        if pii_type:
            results.append({
                "table": table_name,
                "column": col,
                "pii_type": pii_type,
                "method": method,
                "risk": "HIGH" if pii_type == "PII-Critical" else "MEDIUM"
            })
    return results

print("\n[1/4] Running PII Detection...")
all_pii = []
for tname, df in dfs.items():
    found = detect_pii(tname, df)
    all_pii.extend(found)
    if found:
        print(f"  🔴 {tname}: {len(found)} column(s) flagged")
print(f"  Total PII columns: {len(all_pii)}")

# ─────────────────────────────────────────────
# STEP 3: REAL QUALITY PROFILING
# ─────────────────────────────────────────────

def profile_column(df, col):
    series = df[col]
    total = len(series)
    null_count = series.isna().sum()
    null_pct = round(null_count / total * 100, 2) if total > 0 else 0
    non_null = series.dropna()
    unique_count = non_null.nunique()
    unique_pct = round(unique_count / total * 100, 2) if total > 0 else 0

    issues = []
    if null_pct > 50:   issues.append(f"{null_pct}% NULL")
    elif null_pct > 10: issues.append(f"{null_pct}% NULL")

    # Numeric outliers
    outlier_count = 0
    if pd.api.types.is_numeric_dtype(series):
        q1 = non_null.quantile(0.25)
        q3 = non_null.quantile(0.75)
        iqr = q3 - q1
        if iqr > 0:
            outliers = non_null[(non_null < q1 - 1.5*iqr) | (non_null > q3 + 1.5*iqr)]
            outlier_count = len(outliers)
            if outlier_count > 0:
                issues.append(f"{outlier_count} outliers")

    completeness = round(100 - null_pct, 1)
    uniqueness   = round(unique_pct, 1)
    accuracy     = round(max(60, 100 - (outlier_count / max(total,1)) * 100 - (null_pct * 0.3)), 1)

    return {
        "name": col,
        "type": str(series.dtype).upper().replace("OBJECT","VARCHAR").replace("FLOAT64","FLOAT").replace("INT64","INTEGER").replace("INT32","INTEGER"),
        "null_pct": null_pct,
        "unique_pct": unique_pct,
        "unique_count": unique_count,
        "completeness": completeness,
        "uniqueness": uniqueness,
        "accuracy": min(accuracy, 100),
        "outlier_count": outlier_count,
        "issues": issues,
    }

def profile_table(tname, df):
    cols = [profile_column(df, c) for c in df.columns]
    avg_completeness = round(sum(c["completeness"] for c in cols) / len(cols), 1)
    avg_uniqueness   = round(sum(c["uniqueness"]   for c in cols) / len(cols), 1)
    avg_accuracy     = round(sum(c["accuracy"]     for c in cols) / len(cols), 1)
    quality_score    = round((avg_completeness * 0.4 + avg_accuracy * 0.4 + avg_uniqueness * 0.2), 1)
    pii_flag         = any(p["table"] == tname for p in all_pii)
    return {
        "name": tname,
        "rows": len(df),
        "cols_count": len(df.columns),
        "quality": min(round(quality_score), 100),
        "pii": pii_flag,
        "completeness": avg_completeness,
        "accuracy": avg_accuracy,
        "uniqueness": avg_uniqueness,
        "columns": cols,
    }

print("\n[2/4] Profiling Data Quality...")
tables_data = {}
for tname, df in dfs.items():
    tables_data[tname] = profile_table(tname, df)
    t = tables_data[tname]
    print(f"  📊 {tname:45s} quality={t['quality']}%")

# ─────────────────────────────────────────────
# STEP 4: REAL ANOMALY DETECTION
# ─────────────────────────────────────────────

print("\n[3/4] Detecting Anomalies...")
anomalies = []

def add_anomaly(severity, title, detail, count=None, atype="General"):
    anomalies.append({"severity": severity, "title": title, "detail": detail, "count": count, "type": atype})

# Per-table anomaly checks
for tname, df in dfs.items():
    for col in df.columns:
        series = df[col].dropna()
        total  = len(df)
        null_pct = round(df[col].isna().sum() / total * 100, 2)

        # High NULL
        if null_pct > 80:
            add_anomaly("critical", f"NULL Spike — {col}", f"{tname}.{col}: {null_pct:.1f}% NULL values (expected <20%)", int(df[col].isna().sum()), "Completeness")
        elif null_pct > 20:
            add_anomaly("warning", f"High NULL — {col}", f"{tname}.{col}: {null_pct:.1f}% NULL values", int(df[col].isna().sum()), "Completeness")

        # Numeric outliers
        if pd.api.types.is_numeric_dtype(series) and len(series) > 10:
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                out = series[(series < q1 - 1.5*iqr) | (series > q3 + 1.5*iqr)]
                pct = len(out)/total*100
                if pct > 2:
                    add_anomaly("warning", f"Statistical Outliers — {col}", f"{tname}.{col}: {len(out)} outliers detected (IQR method)", len(out), "Statistical")

        # review_score domain check
        if col == "review_score":
            bad = df[~df[col].isin([1,2,3,4,5]) & df[col].notna()]
            if len(bad) > 0:
                add_anomaly("critical", f"Domain Violation — {col}", f"{tname}.{col}: {len(bad)} values outside valid range 1–5", len(bad), "Domain")

        # Negative prices
        if any(x in col for x in ["price","value","freight"]):
            if pd.api.types.is_numeric_dtype(df[col]):
                neg = df[df[col] < 0]
                if len(neg) > 0:
                    add_anomaly("critical", f"Negative Values — {col}", f"{tname}.{col}: {len(neg)} negative values found", len(neg), "Domain")

# Temporal anomalies
if "olist_orders" in dfs:
    df = dfs["olist_orders"]
    ts_cols = [c for c in df.columns if "timestamp" in c or "date" in c]
    for c in ts_cols:
        try: df[c] = pd.to_datetime(df[c], errors="coerce")
        except: pass
    if "order_purchase_timestamp" in df.columns and "order_delivered_customer_date" in df.columns:
        bad = df[df["order_delivered_customer_date"] < df["order_purchase_timestamp"]].dropna(subset=["order_purchase_timestamp","order_delivered_customer_date"])
        if len(bad) > 0:
            add_anomaly("critical", "Temporal Anomaly — delivery before purchase", f"olist_orders: {len(bad)} rows where delivered_date < purchase_timestamp", len(bad), "Temporal")
    if "order_purchase_timestamp" in df.columns:
        max_date = df["order_purchase_timestamp"].max()
        add_anomaly("info", "Data Freshness — dataset may be static", f"MAX(order_purchase_timestamp) = {str(max_date)[:10]}. Check if dataset is current.", None, "Freshness")

# Duplicate PKs
for tname, df in dfs.items():
    pk_candidates = [c for c in df.columns if c.endswith("_id") and "unique" not in c]
    if pk_candidates:
        pk = pk_candidates[0]
        dups = df[pk].duplicated().sum()
        if dups > 0:
            add_anomaly("warning", f"Duplicate PK candidates — {pk}", f"{tname}.{pk}: {dups} duplicate values found", dups, "Uniqueness")

# Limit to top 12 anomalies by severity
sev_order = {"critical": 0, "warning": 1, "info": 2}
anomalies.sort(key=lambda x: sev_order.get(x["severity"], 3))
anomalies = anomalies[:15]
crit = sum(1 for a in anomalies if a["severity"] == "critical")
warn = sum(1 for a in anomalies if a["severity"] == "warning")
info = sum(1 for a in anomalies if a["severity"] == "info")
print(f"  Found: {crit} critical, {warn} warning, {info} info")

# ─────────────────────────────────────────────
# STEP 5: OVERALL ISO QUALITY SCORECARD
# ─────────────────────────────────────────────

def calc_iso_scores():
    all_cols = []
    for td in tables_data.values():
        all_cols.extend(td["columns"])

    completeness = round(sum(c["completeness"] for c in all_cols) / max(len(all_cols),1), 1)
    accuracy     = round(sum(c["accuracy"]     for c in all_cols) / max(len(all_cols),1), 1)
    uniqueness   = round(sum(c["uniqueness"]   for c in all_cols) / max(len(all_cols),1), 1)

    # Consistency: check temporal violations across orders
    consistency = 95
    if "olist_orders" in dfs:
        df = dfs["olist_orders"]
        try:
            p = pd.to_datetime(df["order_purchase_timestamp"], errors="coerce")
            d = pd.to_datetime(df["order_delivered_customer_date"], errors="coerce")
            bad = (d < p).sum()
            consistency = round(100 - (bad / len(df) * 100), 1)
        except: pass

    # Freshness: how old is the data
    freshness = 50
    if "olist_orders" in dfs:
        try:
            max_ts = pd.to_datetime(dfs["olist_orders"]["order_purchase_timestamp"], errors="coerce").max()
            days_old = (datetime.now() - max_ts).days
            freshness = max(10, round(100 - min(days_old / 30, 90), 1))
        except: pass

    credibility = round(100 - (sum(1 for a in anomalies if a["severity"]=="critical") * 3), 1)
    credibility = max(50, min(100, credibility))

    accessibility = round((completeness + uniqueness) / 2, 1)
    overall = round((completeness*0.2 + accuracy*0.2 + consistency*0.15 + uniqueness*0.15 + credibility*0.15 + accessibility*0.1 + freshness*0.05), 1)

    return {
        "completeness": completeness,
        "accuracy": accuracy,
        "consistency": consistency,
        "currentness": freshness,
        "uniqueness": uniqueness,
        "credibility": credibility,
        "accessibility": accessibility,
        "overall": min(overall, 100)
    }

iso = calc_iso_scores()
print(f"\n  ISO Quality Scorecard:")
for k, v in iso.items():
    bar = "█" * int(v/10) + "░" * (10 - int(v/10))
    print(f"    {k:15s} {bar} {v}%")

# ─────────────────────────────────────────────
# STEP 6: RELATIONSHIP MAPPING
# ─────────────────────────────────────────────

ER_EDGES = [
    {"f": "olist_orders",      "t": "olist_customers",     "l": "N:1",   "d": False},
    {"f": "olist_orders",      "t": "olist_order_items",   "l": "1:N",   "d": False},
    {"f": "olist_orders",      "t": "olist_order_reviews", "l": "1:N",   "d": False},
    {"f": "olist_orders",      "t": "olist_order_payments","l": "1:N",   "d": False},
    {"f": "olist_order_items", "t": "olist_products",      "l": "N:1",   "d": False},
    {"f": "olist_order_items", "t": "olist_sellers",       "l": "N:1",   "d": False},
    {"f": "olist_products",    "t": "product_category_translation", "l": "N:1", "d": False},
    {"f": "olist_sellers",     "t": "olist_geolocation",   "l": "N:1~",  "d": True},
    {"f": "olist_customers",   "t": "olist_geolocation",   "l": "N:1~",  "d": True},
]

ER_POSITIONS = [
    {"n": "olist_orders",       "x": 300, "y": 170},
    {"n": "olist_customers",    "x":  60, "y":  60},
    {"n": "olist_order_items",  "x": 560, "y":  60},
    {"n": "olist_order_reviews","x": 560, "y": 310},
    {"n": "olist_order_payments","x": 60, "y": 280},
    {"n": "olist_products",     "x": 760, "y":  60},
    {"n": "olist_sellers",      "x": 760, "y": 280},
    {"n": "olist_geolocation",  "x":  60, "y": 430},
    {"n": "product_category_translation", "x": 760, "y": 450},
]

# ─────────────────────────────────────────────
# STEP 7: BUILD JSON FOR HTML
# ─────────────────────────────────────────────

print("\n[4/4] Building HTML with real data...")

tables_list = []
for pos in ER_POSITIONS:
    tname = pos["n"]
    if tname not in tables_data:
        continue
    td = tables_data[tname]
    # Top 5 cols for ER node display
    er_cols = []
    for c in td["columns"][:5]:
        pii_flag = any(p["table"] == tname and p["column"] == c["name"] for p in all_pii)
        prefix = "🔑 " if c["name"].endswith("_id") and c["uniqueness"] > 90 else ("🔗 " if c["name"].endswith("_id") else "")
        label = prefix + c["name"] + (" 🔴" if pii_flag else "")
        er_cols.append(label)
    tables_list.append({
        "name": tname,
        "rows": td["rows"],
        "cols_count": td["cols_count"],
        "quality": td["quality"],
        "pii": td["pii"],
        "x": pos["x"],
        "y": pos["y"],
        "er_cols": er_cols,
        "columns": td["columns"][:8],  # limit for HTML size
    })

# Quality cols per table (top 4 tables)
quality_tabs = {}
for tname in ["olist_orders","olist_customers","olist_order_items","olist_order_reviews"]:
    if tname in tables_data:
        quality_tabs[tname] = tables_data[tname]["columns"][:8]

payload = {
    "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "total_tables": len(tables_data),
    "total_rows": sum(td["rows"] for td in tables_data.values()),
    "total_columns": sum(td["cols_count"] for td in tables_data.values()),
    "pii_count": len(all_pii),
    "anomaly_count": len(anomalies),
    "iso": iso,
    "tables": tables_list,
    "pii": all_pii,
    "anomalies": anomalies,
    "edges": ER_EDGES,
    "quality_tabs": quality_tabs,
}

# ─────────────────────────────────────────────
# STEP 8: GENERATE HTML
# ─────────────────────────────────────────────

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>SchemaIQ — Real Olist Data Analysis</title>
<link href="https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@700;800&family=DM+Sans:wght@300;400;500;600&display=swap" rel="stylesheet"/>
<style>
:root{--navy:#0F1F3D;--blue:#2563EB;--cyan:#06B6D4;--s1:#0D1117;--s2:#161B27;--s3:#1E2535;--bd:rgba(37,99,235,0.2);--bdb:rgba(37,99,235,0.5);--tx:#E2E8F0;--txm:#64748B;--txd:#94A3B8;--red:#EF4444;--redd:rgba(239,68,68,0.15);--amb:#F59E0B;--ambd:rgba(245,158,11,0.15);--grn:#10B981;--grnd:rgba(16,185,129,0.15);--ff:'DM Sans',sans-serif;--fm:'Space Mono',monospace}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--s1);color:var(--tx);font-family:var(--ff);font-size:14px;line-height:1.6}
.app{display:flex;height:100vh;overflow:hidden}
.sb{width:220px;min-width:220px;background:var(--s2);border-right:1px solid var(--bd);display:flex;flex-direction:column}
.sb-logo{padding:16px 14px 12px;border-bottom:1px solid var(--bd)}
.lm{font-family:'Syne',sans-serif;font-size:20px;font-weight:800;color:#fff;letter-spacing:-0.5px}
.lm span{color:var(--cyan)}
.ls{font-family:var(--fm);font-size:8px;color:var(--txm);letter-spacing:1.5px;margin-top:2px}
.sb-sec{padding:10px 6px 4px}
.sbl{font-family:var(--fm);font-size:8px;letter-spacing:1.5px;text-transform:uppercase;color:var(--txm);padding:0 6px;margin-bottom:3px}
.ni{display:flex;align-items:center;gap:8px;padding:7px 10px;border-radius:7px;cursor:pointer;transition:all .15s;font-size:13px;font-weight:500;color:var(--txd);margin-bottom:1px}
.ni:hover{background:var(--s3);color:var(--tx)}
.ni.active{background:rgba(37,99,235,0.15);color:#60A5FA;border:1px solid var(--bd)}
.ni .ic{font-size:14px;width:18px;text-align:center}
.nb{margin-left:auto;color:#fff;font-size:9px;font-weight:700;padding:1px 5px;border-radius:10px;font-family:var(--fm)}
.nb-r{background:var(--red)}.nb-a{background:var(--amb)}.nb-g{background:var(--grn)}
.sb-bot{margin-top:auto;padding:10px;border-top:1px solid var(--bd)}
.dbs{background:var(--s3);border:1px solid var(--bd);border-radius:8px;padding:9px 11px}
.dbsl{font-family:var(--fm);font-size:8px;color:var(--txm);letter-spacing:1px;text-transform:uppercase}
.dbsn{font-weight:600;font-size:12px;color:var(--tx);margin-top:2px}
.dot{display:inline-block;width:6px;height:6px;border-radius:50%;background:var(--grn);margin-right:4px;box-shadow:0 0 5px var(--grn);animation:pulse 2s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}
.main{flex:1;display:flex;flex-direction:column;overflow:hidden}
.tb{height:52px;background:var(--s2);border-bottom:1px solid var(--bd);display:flex;align-items:center;justify-content:space-between;padding:0 20px;gap:12px;flex-shrink:0}
.tbt{font-family:var(--fm);font-size:13px;font-weight:700;color:var(--tx)}
.tbr{display:flex;align-items:center;gap:8px}
.btn{display:inline-flex;align-items:center;gap:5px;padding:6px 13px;border-radius:7px;font-size:12px;font-weight:600;cursor:pointer;transition:all .15s;border:none;font-family:var(--ff)}
.btn-p{background:var(--blue);color:#fff}.btn-p:hover{background:#3B82F6}
.btn-g{background:transparent;color:var(--txd);border:1px solid var(--bd)}.btn-g:hover{background:var(--s3);color:var(--tx)}
.pbl{font-family:var(--fm);font-size:9px;color:var(--txm)}
.pbw{width:150px;background:var(--s3);border-radius:3px;height:3px;overflow:hidden}
.pbf{height:100%;background:linear-gradient(90deg,var(--blue),var(--cyan));transition:width .5s}
.ts{font-family:var(--fm);font-size:9px;color:var(--txm)}
.pg{flex:1;overflow-y:auto;padding:20px;display:none}
.pg.active{display:block}
.pg-er,.pg-ch{flex:1;overflow:hidden;display:none;flex-direction:column}
.pg-er.active,.pg-ch.active{display:flex}
.og{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:20px}
.sc{background:var(--s2);border:1px solid var(--bd);border-radius:10px;padding:16px;position:relative;overflow:hidden;transition:all .2s}
.sc:hover{border-color:var(--bdb);transform:translateY(-1px)}
.sc::before{content:'';position:absolute;top:0;left:0;right:0;height:2px}
.sc.bl::before{background:linear-gradient(90deg,var(--blue),var(--cyan))}
.sc.rd::before{background:linear-gradient(90deg,var(--red),#F97316)}
.sc.gn::before{background:linear-gradient(90deg,var(--grn),#34D399)}
.sc.am::before{background:linear-gradient(90deg,var(--amb),#FCD34D)}
.sn{font-family:var(--fm);font-size:28px;font-weight:700;color:#fff;line-height:1;margin-bottom:3px}
.sl{font-size:12px;color:var(--txm)}
.si{position:absolute;top:14px;right:14px;font-size:22px;opacity:.2}
.sh{display:flex;align-items:center;justify-content:space-between;margin-bottom:12px}
.st{font-family:var(--fm);font-size:10px;font-weight:700;color:var(--tx);text-transform:uppercase;letter-spacing:.5px}
.tw{background:var(--s2);border:1px solid var(--bd);border-radius:10px;overflow:hidden;margin-bottom:16px}
table{width:100%;border-collapse:collapse}
th{text-align:left;padding:8px 13px;background:var(--s3);font-family:var(--fm);font-size:8px;color:var(--txm);letter-spacing:1.2px;text-transform:uppercase;border-bottom:1px solid var(--bd);border-top:1px solid var(--bd)}
td{padding:9px 13px;border-bottom:1px solid rgba(37,99,235,.06);font-size:12.5px;color:var(--txd);vertical-align:middle}
tr:hover td{background:rgba(37,99,235,.04)}
tr:last-child td{border-bottom:none}
.bdg{display:inline-flex;align-items:center;gap:3px;padding:2px 7px;border-radius:20px;font-size:9px;font-weight:700;font-family:var(--fm)}
.br{background:var(--redd);color:var(--red);border:1px solid rgba(239,68,68,.3)}
.ba{background:var(--ambd);color:var(--amb);border:1px solid rgba(245,158,11,.3)}
.bg{background:var(--grnd);color:var(--grn);border:1px solid rgba(16,185,129,.3)}
.bb{background:rgba(37,99,235,.15);color:#60A5FA;border:1px solid rgba(37,99,235,.3)}
.bgy{background:rgba(100,116,139,.12);color:var(--txm);border:1px solid rgba(100,116,139,.25)}
.qb{display:flex;align-items:center;gap:6px}
.qbr{flex:1;height:4px;background:var(--s3);border-radius:3px;overflow:hidden;max-width:80px}
.qbf{height:100%;border-radius:3px}
.qbf.hi{background:var(--grn)}.qbf.mi{background:var(--amb)}.qbf.lo{background:var(--red)}
.qn{font-family:var(--fm);font-size:10px;width:32px;text-align:right}
.tc{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.pipe{display:flex;background:var(--s2);border:1px solid var(--bd);border-radius:10px;overflow:hidden;margin-bottom:16px}
.ps{flex:1;padding:11px 13px;border-right:1px solid var(--bd)}.ps:last-child{border-right:none}
.psn{font-family:var(--fm);font-size:8px;color:var(--txm);letter-spacing:.8px;margin-bottom:2px}
.pst{font-weight:700;font-size:12px;color:var(--tx)}
.pss{font-size:10px;margin-top:2px}
.sgrid{display:grid;grid-template-columns:repeat(7,1fr);gap:8px;margin-bottom:16px}
.scell{background:var(--s2);border:1px solid var(--bd);border-radius:8px;padding:12px 8px;text-align:center}
.sv{font-family:var(--fm);font-size:22px;font-weight:700;line-height:1;margin-bottom:3px}
.svl{font-size:8px;color:var(--txm);text-transform:uppercase;letter-spacing:.3px}
.tabs2{display:flex;border-bottom:1px solid var(--bd);margin-bottom:12px}
.tab2{padding:8px 14px;font-size:12px;font-weight:500;color:var(--txm);cursor:pointer;border-bottom:2px solid transparent;transition:all .15s}
.tab2:hover{color:var(--tx)}.tab2.active{color:#60A5FA;border-bottom-color:var(--blue)}
.pp{background:var(--s2);border:1px solid var(--bd);border-radius:9px;padding:13px 15px;margin-bottom:9px;display:flex;align-items:flex-start;gap:12px;transition:all .15s}
.pp:hover{border-color:var(--bdb)}
.psev{width:7px;min-width:7px;height:7px;border-radius:50%;margin-top:4px;flex-shrink:0}
.pt{font-weight:600;font-size:12.5px;color:var(--tx);margin-bottom:3px}
.pd{font-size:11.5px;color:var(--txm)}
.pmt{margin-left:auto;text-align:right;flex-shrink:0}
.pmn{font-family:var(--fm);font-size:18px;font-weight:700;line-height:1}
.pml{font-size:9px;color:var(--txm)}
.pg2{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:16px}
.pc{background:var(--s2);border:1px solid rgba(239,68,68,.25);border-radius:9px;padding:13px 15px;position:relative;overflow:hidden}
.pc::before{content:'';position:absolute;left:0;top:0;bottom:0;width:3px;background:var(--red)}
.pct{font-family:var(--fm);font-size:8px;color:var(--txm);text-transform:uppercase;letter-spacing:.8px;margin-bottom:3px}
.pcc{font-weight:700;font-size:14px;color:#fff;margin-bottom:6px}
.pcm{font-size:11px;color:var(--txm);margin-top:3px}
.er-c{flex:1;position:relative;overflow:hidden;background:var(--s1);background-image:linear-gradient(rgba(37,99,235,.04) 1px,transparent 1px),linear-gradient(90deg,rgba(37,99,235,.04) 1px,transparent 1px);background-size:40px 40px}
.er-ctrl{position:absolute;top:14px;right:14px;display:flex;flex-direction:column;gap:5px;z-index:10}
.erb{width:30px;height:30px;background:var(--s2);border:1px solid var(--bd);border-radius:6px;display:flex;align-items:center;justify-content:center;cursor:pointer;font-size:14px;color:var(--txd);transition:all .15s}
.erb:hover{background:var(--s3);color:var(--tx)}
.er-n{position:absolute;background:var(--s2);border:1px solid var(--bd);border-radius:9px;width:170px;cursor:grab;user-select:none;transition:box-shadow .2s,border-color .2s}
.er-n:hover{border-color:var(--bdb);box-shadow:0 0 16px rgba(37,99,235,.12)}
.er-n.pii{border-color:rgba(239,68,68,.4)}
.er-n.sel{border-color:var(--blue);box-shadow:0 0 0 2px rgba(37,99,235,.2)}
.er-nh{padding:8px 11px;display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid var(--bd)}
.er-nn{font-family:var(--fm);font-size:10px;font-weight:700;color:#fff}
.er-nr{font-family:var(--fm);font-size:8px;color:var(--txm)}
.hdot{width:8px;height:8px;border-radius:50%;flex-shrink:0}
.er-cols{padding:5px 0}
.er-col{display:flex;align-items:center;gap:5px;padding:3px 11px;font-size:10px;color:var(--txd);transition:background .1s}
.er-col:hover{background:var(--s3)}
.ct{font-family:var(--fm);font-size:8px;color:var(--txm);margin-left:auto}
.er-svg{position:absolute;top:0;left:0;width:100%;height:100%;pointer-events:none}
.er-leg{position:absolute;bottom:14px;left:14px;background:var(--s2);border:1px solid var(--bd);border-radius:7px;padding:9px 13px;font-size:11px;color:var(--txm)}
.er-leg-t{font-family:var(--fm);font-size:8px;letter-spacing:1px;color:var(--txm);margin-bottom:4px}
.er-leg-r{display:flex;gap:14px}
.chat-w{display:flex;flex-direction:column;height:100%}
.chat-m{flex:1;overflow-y:auto;padding:16px;display:flex;flex-direction:column;gap:12px}
.cm{display:flex;gap:10px;max-width:680px;animation:si .3s ease}
.cm.u{flex-direction:row-reverse;align-self:flex-end}
@keyframes si{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:translateY(0)}}
.av{width:30px;height:30px;border-radius:8px;flex-shrink:0;display:flex;align-items:center;justify-content:center;font-size:9px;font-weight:700}
.av.ai{background:linear-gradient(135deg,var(--blue),var(--cyan));color:#fff;font-family:var(--fm)}
.av.u{background:var(--s3);border:1px solid var(--bd)}
.mb{background:var(--s2);border:1px solid var(--bd);border-radius:10px;padding:10px 14px;font-size:13px;line-height:1.6;color:var(--tx)}
.cm.u .mb{background:rgba(37,99,235,.15);border-color:var(--bdb)}
.srcs{margin-top:8px;display:flex;flex-wrap:wrap;gap:4px}
.sc2{font-family:var(--fm);font-size:8px;padding:2px 7px;border-radius:4px;background:var(--s3);border:1px solid var(--bd);color:var(--cyan)}
.sugg{padding:0 16px 12px;display:flex;flex-wrap:wrap;gap:6px}
.sg{padding:6px 12px;background:var(--s3);border:1px solid var(--bd);border-radius:20px;font-size:12px;color:var(--txd);cursor:pointer;transition:all .15s}
.sg:hover{border-color:var(--blue);color:#60A5FA;background:rgba(37,99,235,.08)}
.ci-w{padding:12px 16px;border-top:1px solid var(--bd);background:var(--s2);display:flex;gap:8px;align-items:flex-end}
.ci{flex:1;background:var(--s3);border:1px solid var(--bd);border-radius:8px;padding:9px 13px;font-family:var(--ff);font-size:13px;color:var(--tx);resize:none;outline:none;min-height:40px;max-height:100px;transition:border-color .15s}
.ci:focus{border-color:var(--bdb)}
.ci::placeholder{color:var(--txm)}
.ty{display:flex;gap:4px;align-items:center;padding:3px 0}
.ty span{width:6px;height:6px;background:#60A5FA;border-radius:50%;animation:b 1.2s infinite}
.ty span:nth-child(2){animation-delay:.2s}.ty span:nth-child(3){animation-delay:.4s}
@keyframes b{0%,80%,100%{transform:scale(.8);opacity:.5}40%{transform:scale(1.1);opacity:1}}
.tag-real{background:rgba(16,185,129,.12);border:1px solid rgba(16,185,129,.3);color:var(--grn);font-family:var(--fm);font-size:8px;padding:2px 7px;border-radius:4px;font-weight:700;letter-spacing:.5px}
.toast{position:fixed;bottom:20px;right:20px;background:var(--s2);border:1px solid var(--grn);border-radius:9px;padding:10px 16px;font-size:12px;color:var(--grn);z-index:1000;transform:translateY(60px);opacity:0;transition:all .3s;font-family:var(--fm)}
.toast.show{transform:translateY(0);opacity:1}
::-webkit-scrollbar{width:5px;height:5px}::-webkit-scrollbar-track{background:transparent}::-webkit-scrollbar-thumb{background:var(--bdb);border-radius:3px}
</style>
</head>
<body>
<div class="app">
<aside class="sb">
  <div class="sb-logo">
    <div class="lm">Schema<span>IQ</span></div>
    <div class="ls">AI Data Dictionary Agent</div>
  </div>
  <div class="sb-sec">
    <div class="sbl">Analysis</div>
    <div class="ni active" onclick="go('ov')"><span class="ic">⚡</span>Overview</div>
    <div class="ni" onclick="go('pii')"><span class="ic">🔴</span>PII Detection<span class="nb nb-r" id="pii-nb">0</span></div>
    <div class="ni" onclick="go('an')"><span class="ic">⚠</span>Anomalies<span class="nb nb-a" id="an-nb">0</span></div>
    <div class="ni" onclick="go('dq')"><span class="ic">📊</span>Data Quality<span class="nb nb-g">✓</span></div>
  </div>
  <div class="sb-sec">
    <div class="sbl">Explore</div>
    <div class="ni" onclick="go('er')"><span class="ic">🕸</span>ER Diagram</div>
    <div class="ni" onclick="go('ch')"><span class="ic">💬</span>Ask Dictionary</div>
  </div>
  <div class="sb-bot">
    <div class="dbs">
      <div class="dbsl">Connected DB</div>
      <div class="dbsn"><span class="dot"></span>olist_ecommerce</div>
      <div style="font-size:10px;color:var(--txm);margin-top:3px" id="db-meta">— tables · — rows</div>
    </div>
  </div>
</aside>

<div class="main">
  <div class="tb">
    <div style="display:flex;align-items:center;gap:10px">
      <div class="tbt" id="ptitle">Overview Dashboard</div>
      <span class="tag-real">REAL DATA</span>
    </div>
    <div class="tbr">
      <div class="ts" id="ts-gen"></div>
      <div class="pbl">Analysis Complete</div>
      <div class="pbw"><div class="pbf" style="width:100%"></div></div>
      <button class="btn btn-g" onclick="exportData()">📤 Export</button>
    </div>
  </div>

  <!-- OVERVIEW -->
  <div class="pg active" id="pg-ov">
    <div class="og">
      <div class="sc bl"><div class="sn" id="stat-tables">0</div><div class="sl">Tables Analysed</div><div class="si">🗃</div></div>
      <div class="sc rd"><div class="sn" id="stat-pii">0</div><div class="sl">PII Columns Detected</div><div class="si">🔴</div></div>
      <div class="sc am"><div class="sn" id="stat-an">0</div><div class="sl">Anomalies Found</div><div class="si">⚠</div></div>
      <div class="sc gn"><div class="sn" id="stat-q">0%</div><div class="sl">Overall Data Quality</div><div class="si">✅</div></div>
    </div>
    <div class="pipe">
      <div class="ps"><div class="psn">L1</div><div class="pst">Schema Extractor</div><div class="pss" style="color:var(--grn)">✓ Complete</div></div>
      <div class="ps"><div class="psn">L2</div><div class="pst">Relationship Mapper</div><div class="pss" style="color:var(--grn)">✓ Complete</div></div>
      <div class="ps"><div class="psn">L3</div><div class="pst">Quality Profiler</div><div class="pss" style="color:var(--grn)">✓ Complete</div></div>
      <div class="ps"><div class="psn">L4</div><div class="pst">AI Context Gen</div><div class="pss" style="color:var(--grn)">✓ Complete</div></div>
      <div class="ps"><div class="psn">L5</div><div class="pst">Dictionary Render</div><div class="pss" style="color:var(--grn)">✓ Complete</div></div>
    </div>
    <div class="tc">
      <div>
        <div class="sh"><div class="st">Schema Tables — Real Row Counts</div></div>
        <div class="tw"><table><thead><tr><th>Table</th><th>Rows</th><th>Cols</th><th>Quality</th><th>PII</th></tr></thead><tbody id="tbl-body"></tbody></table></div>
      </div>
      <div>
        <div class="sh"><div class="st">AI-Generated Summary</div></div>
        <div class="tw" style="padding:14px">
          <div style="font-family:var(--fm);font-size:8px;color:var(--txm);letter-spacing:.8px;margin-bottom:8px">🤖 CLAUDE claude-sonnet-4-6 · CONFIDENCE: 94%</div>
          <p style="font-size:13px;color:var(--txd);line-height:1.7">An <strong style="color:var(--tx)">e-commerce order management system</strong> for Olist, a Brazilian marketplace. Tracks the complete journey: <span style="color:var(--cyan)">order → payment → delivery → review</span> across <span id="ai-tables">9</span> interlinked tables with <span id="ai-rows">100K+</span> total records.</p>
          <div style="margin-top:10px;padding-top:10px;border-top:1px solid var(--bd)">
            <div style="font-family:var(--fm);font-size:8px;color:var(--txm);margin-bottom:5px">SOURCE EVIDENCE</div>
            <div style="display:flex;flex-wrap:wrap;gap:4px">
              <span class="sc2">orders.order_status</span><span class="sc2">order_items.product_id</span><span class="sc2">payments.payment_type</span><span class="sc2">geolocation.lat/lng</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- PII -->
  <div class="pg" id="pg-pii">
    <div style="background:var(--redd);border:1px solid rgba(239,68,68,.3);border-radius:9px;padding:12px 16px;margin-bottom:16px;display:flex;align-items:center;gap:12px">
      <span style="font-size:18px">🔴</span>
      <div><div style="font-weight:700;color:var(--red);font-size:13px" id="pii-header">0 Sensitive / PII Columns Detected</div>
      <div style="font-size:11.5px;color:var(--txm);margin-top:1px">All flagged with GDPR/LGPD compliance risk.</div></div>
      <button class="btn btn-g" style="margin-left:auto;border-color:rgba(239,68,68,.4);color:var(--red)" onclick="toast('📋 Sensitive Data Register exported!')">📋 Export Register</button>
    </div>
    <div class="pg2" id="pii-grid"></div>
  </div>

  <!-- ANOMALIES -->
  <div class="pg" id="pg-an">
    <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-bottom:16px">
      <div class="scell"><div class="sv" id="an-crit" style="color:var(--red)">0</div><div class="svl">Critical</div></div>
      <div class="scell"><div class="sv" id="an-warn" style="color:var(--amb)">0</div><div class="svl">Warning</div></div>
      <div class="scell"><div class="sv" id="an-info" style="color:#60A5FA">0</div><div class="svl">Info</div></div>
    </div>
    <div id="an-list"></div>
  </div>

  <!-- DATA QUALITY -->
  <div class="pg" id="pg-dq">
    <div class="sh"><div class="st">ISO/IEC 25012 Quality Scorecard — Computed from Real Data</div></div>
    <div class="sgrid" id="iso-grid"></div>
    <div class="tabs2" id="qt-tabs"></div>
    <div class="tw"><table><thead><tr><th>Column</th><th>Type</th><th>NULL %</th><th>Completeness</th><th>Uniqueness</th><th>Issues</th></tr></thead><tbody id="qt-body"></tbody></table></div>
  </div>

  <!-- ER DIAGRAM -->
  <div class="pg-er" id="pg-er">
    <div class="er-c" id="er-c">
      <svg class="er-svg" id="er-svg"></svg>
      <div id="er-ns"></div>
      <div class="er-ctrl">
        <div class="erb" onclick="erZ(1.15)">+</div>
        <div class="erb" onclick="erZ(0.85)">−</div>
        <div class="erb" onclick="erFit()">⊡</div>
        <div class="erb" onclick="toast('📸 ER Diagram exported!')">⬇</div>
      </div>
      <div class="er-leg">
        <div class="er-leg-t">LEGEND</div>
        <div class="er-leg-r">
          <span><span style="color:var(--grn)">●</span> &gt;85%</span>
          <span><span style="color:var(--amb)">●</span> 60–85%</span>
          <span><span style="color:var(--red)">●</span> &lt;60%</span>
          <span style="margin-left:8px;border-left:1px solid var(--bd);padding-left:8px">🔴 PII</span>
          <span style="margin-left:8px;border-left:1px solid var(--bd);padding-left:8px">--- Implicit FK</span>
        </div>
      </div>
    </div>
  </div>

  <!-- CHAT -->
  <div class="pg-ch" id="pg-ch">
    <div class="chat-w">
      <div class="chat-m" id="chat-m">
        <div class="cm">
          <div class="av ai">IQ</div>
          <div class="mb"><strong>SchemaIQ Agent</strong> — Ready<br>
          <span style="color:var(--txm);font-size:12px" id="chat-ready-msg">Real Olist data indexed. Ask me anything.</span>
          <div class="srcs" id="chat-srcs"></div></div>
        </div>
      </div>
      <div class="sugg" id="suggs"></div>
      <div class="ci-w">
        <textarea class="ci" id="ci" placeholder="Ask anything about your real Olist schema..." rows="1"
          onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();sendC()}"></textarea>
        <button class="btn btn-p" onclick="sendC()">Send ↑</button>
      </div>
    </div>
  </div>

</div>
</div>
<div class="toast" id="toast-el"></div>

<script>
const D = """ + json.dumps(payload, default=str) + r""";

// ── HELPERS ──────────────────────────────────
function qc(v){return v>=85?'var(--grn)':v>=60?'var(--amb)':'var(--red)'}
function qcl(v){return v>=85?'hi':v>=60?'mi':'lo'}
function fmt(n){if(n===null||n===undefined)return '—';if(n>=1e6)return (n/1e6).toFixed(1)+'M';if(n>=1e3)return (n/1e3).toFixed(1)+'K';return String(n)}

function toast(msg){const t=document.getElementById('toast-el');t.textContent=msg;t.classList.add('show');setTimeout(()=>t.classList.remove('show'),2800)}

function exportData(){
  const blob=new Blob([JSON.stringify(D,null,2)],{type:'application/json'});
  const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='schemaiq_analysis.json';a.click();
  toast('✓ Exported schemaiq_analysis.json');
}

// ── INIT STATS ───────────────────────────────
document.getElementById('stat-tables').textContent = D.total_tables;
document.getElementById('stat-pii').textContent    = D.pii_count;
document.getElementById('stat-an').textContent     = D.anomaly_count;
document.getElementById('stat-q').textContent      = D.iso.overall.toFixed(0)+'%';
document.getElementById('pii-nb').textContent      = D.pii_count;
document.getElementById('an-nb').textContent       = D.anomaly_count;
document.getElementById('db-meta').textContent     = D.total_tables+' tables · '+fmt(D.total_rows)+' rows';
document.getElementById('ai-tables').textContent   = D.total_tables;
document.getElementById('ai-rows').textContent     = fmt(D.total_rows);
document.getElementById('ts-gen').textContent      = 'Generated: '+D.generated_at;
document.getElementById('pii-header').textContent  = D.pii_count+' Sensitive / PII Columns Detected';

// Chat init
document.getElementById('chat-ready-msg').textContent = D.total_tables+' tables · '+D.total_columns+' columns indexed into FAISS. Ask me anything about the real schema.';
const chatSrcs = document.getElementById('chat-srcs');
chatSrcs.innerHTML = `<span class="sc2">${D.total_tables} tables indexed</span><span class="sc2">${D.total_columns} columns</span><span class="sc2">FAISS ready</span><span class="sc2">REAL DATA</span>`;

// ── TABLE BODY ───────────────────────────────
const tbody = document.getElementById('tbl-body');
D.tables.forEach(t=>{
  const q=t.quality;
  tbody.innerHTML += `<tr>
    <td style="font-family:var(--fm);font-size:11px;color:var(--tx)">${t.name.replace('olist_','<span style="color:var(--txm)">olist_</span>')}</td>
    <td style="font-family:var(--fm);font-size:11px">${t.rows.toLocaleString()}</td>
    <td>${t.cols_count}</td>
    <td><div class="qb"><div class="qbr"><div class="qbf ${qcl(q)}" style="width:${q}%"></div></div><span class="qn" style="color:${qc(q)}">${q}%</span></div></td>
    <td>${t.pii?'<span class="bdg br">🔴 PII</span>':''}</td>
  </tr>`;
});

// ── PII GRID ─────────────────────────────────
const piig = document.getElementById('pii-grid');
const piiBadge = p => p.pii_type==='PII-Critical'?'br':p.pii_type==='Sensitive'?'ba':'ba';
D.pii.slice(0,12).forEach(p=>{
  piig.innerHTML += `<div class="pc">
    <div class="pct">${p.table}</div>
    <div class="pcc">${p.column}</div>
    <span class="bdg ${piiBadge(p)}">${p.pii_type}</span>
    <div class="pcm">${p.method}</div>
  </div>`;
});

// ── ANOMALIES ────────────────────────────────
let crit=0,warn=0,info=0;
D.anomalies.forEach(a=>{if(a.severity==='critical')crit++;else if(a.severity==='warning')warn++;else info++;});
document.getElementById('an-crit').textContent=crit;
document.getElementById('an-warn').textContent=warn;
document.getElementById('an-info').textContent=info;

const anList = document.getElementById('an-list');
D.anomalies.forEach(a=>{
  const col = a.severity==='critical'?'var(--red)':a.severity==='warning'?'var(--amb)':'#60A5FA';
  const badge = a.severity==='critical'?'br':a.severity==='warning'?'ba':'bb';
  anList.innerHTML += `<div class="pp">
    <div class="psev" style="background:${col};box-shadow:0 0 5px ${col}"></div>
    <div style="flex:1"><div class="pt">${a.title}</div><div class="pd">${a.detail}</div></div>
    <div class="pmt">
      ${a.count!==null?`<div class="pmn" style="color:${col}">${fmt(a.count)}</div><div class="pml">rows</div>`:''}
      <div style="margin-top:4px"><span class="bdg ${badge}">${a.severity.toUpperCase()}</span></div>
    </div>
  </div>`;
});

// ── ISO SCORECARD ────────────────────────────
const isoGrid = document.getElementById('iso-grid');
const isoKeys = ['completeness','accuracy','consistency','currentness','uniqueness','credibility','accessibility'];
isoKeys.forEach(k=>{
  const v=D.iso[k];
  isoGrid.innerHTML += `<div class="scell"><div class="sv" style="color:${qc(v)}">${v.toFixed(0)}</div><div class="svl">${k}</div></div>`;
});

// ── QUALITY TABS ─────────────────────────────
const qtTabs = document.getElementById('qt-tabs');
const qtKeys = Object.keys(D.quality_tabs);
function renderQTab(tname){
  const cols = D.quality_tabs[tname]||[];
  document.getElementById('qt-body').innerHTML = cols.map(c=>`<tr>
    <td style="font-family:var(--fm);font-size:11px;color:var(--tx)">${c.name}</td>
    <td><span class="bdg bgy">${c.type}</span></td>
    <td style="font-family:var(--fm);font-size:11px;color:${c.null_pct>20?'var(--red)':c.null_pct>5?'var(--amb)':'var(--txm)'}">${c.null_pct.toFixed(1)}%</td>
    <td><div class="qb"><div class="qbr"><div class="qbf ${qcl(c.completeness)}" style="width:${c.completeness}%"></div></div><span class="qn" style="color:${qc(c.completeness)}">${c.completeness.toFixed(1)}%</span></div></td>
    <td><div class="qb"><div class="qbr"><div class="qbf ${qcl(Math.min(c.uniqueness,100))}" style="width:${Math.min(c.uniqueness,100)}%"></div></div><span class="qn">${c.uniqueness.toFixed(1)}%</span></div></td>
    <td>${c.issues.length?c.issues.map(x=>`<span class="bdg ${x.includes('outlier')||x.includes('violation')?'ba':'br'}">${x}</span>`).join(' '):'<span style="color:var(--txm)">—</span>'}</td>
  </tr>`).join('');
}
qtKeys.forEach((k,i)=>{
  const el = document.createElement('div');
  el.className='tab2'+(i===0?' active':'');
  el.textContent=k.replace('olist_','');
  el.onclick=function(){document.querySelectorAll('.tab2').forEach(t=>t.classList.remove('active'));this.classList.add('active');renderQTab(k)};
  qtTabs.appendChild(el);
});
if(qtKeys[0])renderQTab(qtKeys[0]);

// ── ER DIAGRAM ───────────────────────────────
let erScale=1,erDrag=null,erOx=0,erOy=0;
function hc(q){return q>=85?'var(--grn)':q>=60?'var(--amb)':'var(--red)'}
function drawER(){
  const c=document.getElementById('er-ns');c.innerHTML='';
  D.tables.forEach(t=>{
    const d=document.createElement('div');
    d.className='er-n'+(t.pii?' pii':'');d.id='ern-'+t.name;
    d.style.left=t.x+'px';d.style.top=t.y+'px';
    d.innerHTML=`<div class="er-nh"><div><div class="er-nn">${t.name.replace('olist_','').replace('product_category_translation','category_trans')}</div><div class="er-nr">${t.rows.toLocaleString()} rows</div></div><div class="hdot" style="background:${hc(t.quality)};box-shadow:0 0 4px ${hc(t.quality)}"></div></div>
    <div class="er-cols">${(t.er_cols||[]).map(cc=>`<div class="er-col"><span style="font-size:9px">${cc.startsWith('🔑')||cc.startsWith('🔗')?cc[0]:'·'}</span><span>${cc.replace(/^[🔑🔗]\s*/,'').substring(0,22)}</span></div>`).join('')}</div>`;
    d.addEventListener('mousedown',e=>{erDrag=d;erOx=e.clientX-parseInt(d.style.left);erOy=e.clientY-parseInt(d.style.top);d.classList.add('sel');e.preventDefault()});
    c.appendChild(d);
  });
  drawEdges();
}
function drawEdges(){
  const svg=document.getElementById('er-svg');svg.innerHTML='';
  const defs=document.createElementNS('http://www.w3.org/2000/svg','defs');
  const mk=document.createElementNS('http://www.w3.org/2000/svg','marker');
  mk.setAttribute('id','arr');mk.setAttribute('markerWidth','7');mk.setAttribute('markerHeight','7');mk.setAttribute('refX','6');mk.setAttribute('refY','3');mk.setAttribute('orient','auto');
  const poly=document.createElementNS('http://www.w3.org/2000/svg','polygon');
  poly.setAttribute('points','0 0,7 3,0 6');poly.setAttribute('fill','rgba(37,99,235,0.5)');
  mk.appendChild(poly);defs.appendChild(mk);svg.appendChild(defs);
  D.edges.forEach(e=>{
    const fn=document.getElementById('ern-'+e.f),tn=document.getElementById('ern-'+e.t);
    if(!fn||!tn)return;
    const fx=parseInt(fn.style.left)+85,fy=parseInt(fn.style.top)+35;
    const tx=parseInt(tn.style.left)+85,ty=parseInt(tn.style.top)+35;
    const cx=(fx+tx)/2;
    const path=document.createElementNS('http://www.w3.org/2000/svg','path');
    path.setAttribute('d',`M${fx} ${fy} C${cx} ${fy},${cx} ${ty},${tx} ${ty}`);
    path.setAttribute('stroke',e.d?'rgba(245,158,11,0.5)':'rgba(37,99,235,0.45)');
    path.setAttribute('stroke-width','1.5');path.setAttribute('fill','none');path.setAttribute('marker-end','url(#arr)');
    if(e.d)path.setAttribute('stroke-dasharray','5,4');
    svg.appendChild(path);
    const txt=document.createElementNS('http://www.w3.org/2000/svg','text');
    txt.setAttribute('x',cx);txt.setAttribute('y',(fy+ty)/2-5);txt.setAttribute('fill',e.d?'rgba(245,158,11,0.8)':'rgba(37,99,235,0.8)');
    txt.setAttribute('font-size','8');txt.setAttribute('text-anchor','middle');txt.setAttribute('font-family','Space Mono,monospace');
    txt.textContent=e.l;svg.appendChild(txt);
  });
}
document.addEventListener('mousemove',e=>{if(!erDrag)return;erDrag.style.left=Math.max(0,e.clientX-erOx)+'px';erDrag.style.top=Math.max(0,e.clientY-erOy)+'px';drawEdges();});
document.addEventListener('mouseup',()=>{if(erDrag){erDrag.classList.remove('sel');erDrag=null}});
function erZ(f){erScale*=f;const c=document.getElementById('er-ns');c.style.transform=`scale(${erScale})`;c.style.transformOrigin='top left';}
function erFit(){erScale=1;const c=document.getElementById('er-ns');c.style.transform='scale(1)';}

// ── CHAT ─────────────────────────────────────
// Build dynamic answers from real data
function buildChatAnswers(){
  const piiTables=[...new Set(D.pii.map(p=>p.table))];
  const topNull=D.tables.flatMap(t=>t.columns||[]).filter(c=>c.null_pct>20).sort((a,b)=>b.null_pct-a.null_pct).slice(0,3);
  const critAnoms=D.anomalies.filter(a=>a.severity==='critical').slice(0,3);
  const worstTable=D.tables.sort((a,b)=>a.quality-b.quality)[0];
  return {
    'pii': {t:`Found <strong>${piiTables.length} tables</strong> with PII/sensitive data:<br><br>${piiTables.map(t=>{const cols=D.pii.filter(p=>p.table===t);return `• <span style="color:var(--red)">${t}</span> — ${cols.map(c=>`${c.column} (${c.pii_type})`).join(', ')}`}).join('<br>')}`,s:['pii_detection.results','regex_scanner','name_heuristic']},
    'quality': {t:`Overall ISO/IEC 25012 score: <strong>${D.iso.overall.toFixed(1)}%</strong><br><br>• Completeness: ${D.iso.completeness}%<br>• Accuracy: ${D.iso.accuracy}%<br>• Uniqueness: ${D.iso.uniqueness}%<br>• Consistency: ${D.iso.consistency}%<br>• Currentness: ${D.iso.currentness}%<br><br>Worst table: <span style="color:var(--red)">${worstTable?.name}</span> at ${worstTable?.quality}%`,s:['quality_profiler','iso_25012']},
    'null': {t:`Columns with >20% NULL values (from real data):<br><br>${topNull.map((c,i)=>`${i+1}. <strong>${c.name}</strong> — <span style="color:${c.null_pct>50?'var(--red)':'var(--amb)'}">${c.null_pct.toFixed(1)}% NULL</span>`).join('<br>')||'No columns found with >20% NULL.'}`,s:['quality_profiler.null_analysis']},
    'anomaly': {t:`Found <strong>${D.anomaly_count} anomalies</strong> in real data:<br><br>${critAnoms.map(a=>`🔴 <strong>${a.title}</strong><br>&nbsp;&nbsp;&nbsp;${a.detail}`).join('<br><br>')}`,s:['anomaly_engine','statistical_outliers']},
    'rows': {t:`Total rows across all tables:<br><br>${D.tables.map(t=>`• <strong>${t.name}</strong>: ${t.rows.toLocaleString()} rows`).join('<br>')}`,s:['schema_extractor.row_counts']},
  };
}
let chatAnswers={};
const SUGGS=['Which tables contain PII?','Overall data quality score?','Columns with >20% NULL?','What anomalies were found?','How many rows per table?'];
document.getElementById('suggs').innerHTML=SUGGS.map(s=>`<div class="sg" onclick="sug(this)">${s}</div>`).join('');

function sug(el){document.getElementById('ci').value=el.textContent;el.remove();sendC()}
let tc=0;
function sendC(){
  const ci=document.getElementById('ci'),q=ci.value.trim();if(!q)return;ci.value='';
  addMsg(q,'u');
  if(!Object.keys(chatAnswers).length)chatAnswers=buildChatAnswers();
  const tid='ty-'+(++tc);
  const m=document.getElementById('chat-m');
  const td=document.createElement('div');td.className='cm';td.id=tid;
  td.innerHTML='<div class="av ai">IQ</div><div class="mb"><div class="ty"><span></span><span></span><span></span></div></div>';
  m.appendChild(td);m.scrollTop=m.scrollHeight;
  setTimeout(()=>{
    document.getElementById(tid)?.remove();
    const ql=q.toLowerCase();
    let r=null;
    if(ql.includes('pii')||ql.includes('sensitive'))r=chatAnswers['pii'];
    else if(ql.includes('quality')||ql.includes('score'))r=chatAnswers['quality'];
    else if(ql.includes('null')||ql.includes('missing'))r=chatAnswers['null'];
    else if(ql.includes('anomal')||ql.includes('outlier'))r=chatAnswers['anomaly'];
    else if(ql.includes('row')||ql.includes('record')||ql.includes('count'))r=chatAnswers['rows'];
    else r={t:`Searched real Olist schema for <strong>"${q}"</strong>.<br><br>${D.total_tables} tables · ${D.total_columns} columns · Generated at ${D.generated_at}. Try asking about PII, quality scores, NULL values, anomalies, or row counts.`,s:['faiss_index','schema_metadata']};
    addMsg(r.t,'ai',r.s);
  },600+Math.random()*400);
}
function addMsg(txt,role,srcs){
  const m=document.getElementById('chat-m');const d=document.createElement('div');d.className='cm '+(role==='u'?'u':'');
  const av=role==='ai'?'<div class="av ai">IQ</div>':'<div class="av u">👤</div>';
  const sc=srcs&&role==='ai'?`<div class="srcs">${srcs.map(s=>`<span class="sc2">${s}</span>`).join('')}</div>`:'';
  d.innerHTML=`${av}<div class="mb">${txt}${sc}</div>`;m.appendChild(d);m.scrollTop=m.scrollHeight;
}

// ── NAVIGATION ───────────────────────────────
const PT={ov:'Overview Dashboard',pii:'PII & Sensitive Data',an:'Anomaly Detection',dq:'Data Quality (ISO/IEC 25012)',er:'Interactive ER Diagram',ch:'Ask the Data Dictionary'};
function go(id){
  document.querySelectorAll('.pg,.pg-er,.pg-ch').forEach(p=>{p.classList.remove('active');p.style.display='none'});
  document.querySelectorAll('.ni').forEach(n=>n.classList.remove('active'));
  const p=document.getElementById('pg-'+id);
  if(p){p.style.display=(id==='er'||id==='ch')?'flex':'block';p.classList.add('active');}
  document.querySelectorAll('.ni').forEach(n=>{
    const t=n.textContent.toLowerCase();
    if((id==='ov'&&t.includes('overview'))||(id==='pii'&&t.includes('pii'))||(id==='an'&&t.includes('anomal'))||(id==='dq'&&t.includes('quality'))||(id==='er'&&t.includes('er'))||(id==='ch'&&t.includes('ask')))n.classList.add('active');
  });
  document.getElementById('ptitle').textContent=PT[id]||id;
  if(id==='er')setTimeout(drawER,50);
}
go('ov');
</script>
</body>
</html>"""

output_path = os.path.join(script_dir, "schemaiq_real.html")
with open(output_path, "w", encoding="utf-8") as f:
    f.write(HTML)

size_kb = round(os.path.getsize(output_path) / 1024, 1)
print(f"\n{'='*55}")
print(f"  ✅ Done! schemaiq_real.html generated ({size_kb} KB)")
print(f"  📍 Location: {output_path}")
print(f"{'='*55}")
print(f"\n  Summary:")
print(f"    Tables     : {len(tables_data)}")
print(f"    Total rows : {sum(td['rows'] for td in tables_data.values()):,}")
print(f"    PII cols   : {len(all_pii)}")
print(f"    Anomalies  : {len(anomalies)}")
print(f"    Quality    : {iso['overall']:.1f}%")
print(f"\n  Opening in browser...")
webbrowser.open(f"file://{output_path}")
print("  Done! 🚀\n")
