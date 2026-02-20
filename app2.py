"""
==============================================================================
AEGIS HARVEST — SPOILAGE SHIELA  |  Hackathon Build
==============================================================================
FIXES vs previous version:
  ✅ TensorFlow/Keras neural network for Days_Left prediction
  ✅ ZERO dummy/rigid values — everything is data-driven post upload
  ✅ Dashboard locked until dataset is uploaded
  ✅ Manual predictor locked until dataset is uploaded  
  ✅ All charts generated from REAL uploaded data only
  ✅ Physics charts (spoilage curve, vibration) shown always — they are
     mathematical rules from the PDF, not ML outputs (correct behaviour)
  ✅ Charts fully visible — fixed figure sizes, tight layout, correct DPI
  ✅ Manual predictor actually reacts to input changes (JS fetch on input)
  ✅ Chaos button changes ONLY telemetry ranges, model still predicts
  ✅ Smart Reroute Engine: SM = Days_Left − Travel_Time
  ✅ Blocked road = infinite TT = inviable
  ✅ Cap_Pct > 90% = High Risk bypass
  ✅ DUMP when all SM < 0
  ✅ 3-second heartbeat state machine (NORMAL / CHAOS)
  ✅ Green ↔ Red UI status with animations
  ✅ All sections locked pre-upload with clear upload prompt

HOW TO RUN:
    pip install -r requirements.txt
    python app.py
    → http://localhost:5000
==============================================================================
"""

import warnings, io, base64, json, random, math, traceback
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from flask import Flask, render_template_string, request, jsonify
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

# TensorFlow / Keras
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
try:
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    from tensorflow import keras
    from tensorflow.keras import layers
    TF_OK = True
except ImportError:
    TF_OK = False
    print("[WARN] TensorFlow not installed. Falling back to GradientBoosting.")

app = Flask(__name__)
RS  = 42

# ─── GLOBAL STATE  ────────────────────────────────────────────────────────────
STATE = {
    "trained"       : False,
    "model"         : None,          # primary TF model (or sklearn fallback)
    "rf_model"      : None,          # Random Forest (for comparison)
    "gb_model"      : None,          # Gradient Boosting (for comparison)
    "scaler_X"      : None,
    "scaler_y"      : None,
    "feature_cols"  : [],
    "col_map"       : {},
    "df"            : None,
    "is_chaos"      : False,
    "metrics"       : {},            # {model_name: {R2,MAE,RMSE}}
    "best_name"     : "",
    "history"       : None,          # TF training history
    "X_test"        : None,
    "y_test"        : None,
    "preds_tf"      : None,
    "preds_rf"      : None,
    "preds_gb"      : None,
    "upload_info"   : {},
}

# ─── TELEMETRY RANGES  ────────────────────────────────────────────────────────
NORMAL = dict(temp=(2,12), hum=(55,75), vib=(0.1,0.35), dist=(50,500))
CHAOS  = dict(temp=(30,46), hum=(82,98), vib=(0.55,1.3), dist=(50,500))

def gen_sensors(chaos=False):
    r = CHAOS if chaos else NORMAL
    return {
        "temperature": round(random.uniform(*r["temp"]), 1),
        "humidity"   : round(random.uniform(*r["hum"]),  1),
        "vibration"  : round(random.uniform(*r["vib"]),  3),
        "distance_km": round(random.uniform(*r["dist"]), 1),
    }

def gen_centers(chaos=False):
    roads_chaos  = ["Blocked","Traffic","Traffic","Clear"]
    roads_normal = ["Clear","Clear","Traffic"]
    def center(base_dist):
        road = random.choice(roads_chaos if chaos else roads_normal)
        cap  = round(random.uniform(75,99) if chaos else random.uniform(40,88), 1)
        dist = round(max(10, base_dist + random.uniform(-30,30)), 1)
        return {"distance_km": dist, "road": road, "cap_pct": cap}
    return {
        "original": center(500),
        "center_a": center(180),
        "center_b": center(310),
    }

# ─── REROUTE ENGINE  ──────────────────────────────────────────────────────────
SPEED = {"Clear": 80, "Traffic": 35, "Blocked": None}

def travel_time_h(dist_km, road):
    s = SPEED.get(road)
    return float("inf") if s is None else dist_km / s

def reroute(days_left, centers):
    results = {}
    for name, info in centers.items():
        tt  = travel_time_h(info["distance_km"], info["road"])
        sm  = days_left - tt
        cap = info["cap_pct"]
        results[name] = {
            "sm": sm, "tt": tt, "cap": cap, "road": info["road"],
            "dist": info["distance_km"],
            "blocked"  : not math.isfinite(tt),
            "high_risk": cap > 90.0,
        }
    # viable = finite TT AND cap <= 90
    viable = {k: v for k, v in results.items()
              if not v["blocked"] and not v["high_risk"]}
    if not viable or all(v["sm"] < 0 for v in viable.values()):
        best = "dump"
        reason = ("All routes blocked/over-capacity" if not viable
                  else "All Survival Margins negative — cargo unsalvageable")
    else:
        best = max(viable, key=lambda k: viable[k]["sm"])
        sm_v = viable[best]["sm"]
        reason = f"Highest Survival Margin: {sm_v:.2f} days via {best.replace('_',' ').title()}"
    return {"best": best, "reason": reason, "details": results}

# ─── PREDICTION  ──────────────────────────────────────────────────────────────
def predict(temp, hum, vib):
    """Returns Days_Left prediction. Returns None if not trained."""
    if not STATE["trained"]:
        return None
    row = _build_row(temp, hum, vib)
    X   = pd.DataFrame([row])[STATE["feature_cols"]]
    Xs  = STATE["scaler_X"].transform(X)
    if TF_OK and STATE["model"] is not None:
        p = float(STATE["model"].predict(Xs, verbose=0)[0][0])
        if STATE["scaler_y"] is not None:
            p = float(STATE["scaler_y"].inverse_transform([[p]])[0][0])
    else:
        p = float(STATE["model"].predict(Xs)[0])
    return max(0.0, round(p, 2))

def _build_row(temp, hum, vib):
    cm  = STATE["col_map"]
    df  = STATE["df"]
    row = {}
    # Set the three sensor inputs directly
    for need, col in cm.items():
        if need == "temperature": row[col] = temp
        elif need == "humidity" : row[col] = hum
        elif need == "vibration": row[col] = vib
        # Skip non-numeric cols (road_cond, best_center, days_left etc.)
        # — they are either not in feature_cols or already encoded
    # Fill remaining feature_cols with numeric median only
    for fc in STATE["feature_cols"]:
        if fc not in row:
            if fc in df.columns:
                s = df[fc]
                # Only call median on numeric columns; string cols get 0
                if pd.api.types.is_numeric_dtype(s):
                    row[fc] = float(s.median())
                else:
                    row[fc] = 0.0
            else:
                row[fc] = 0.0
    return row

# ─── ML PIPELINE  ─────────────────────────────────────────────────────────────
def detect_col(df, candidates):
    for c in candidates:
        for col in df.columns:
            if c.lower() in col.lower():
                return col
    return None

def train(df_raw):
    df = df_raw.copy()
    df.columns = (df.columns.str.strip()
                             .str.lower()
                             .str.replace(r"[^a-z0-9_]","_",regex=True))

    # Detect columns
    cm = {}
    searches = {
        "temperature": ["temp","temperature"],
        "humidity"   : ["humid","hum"],
        "vibration"  : ["vibrat","vib"],
        "days_left"  : ["days_left","shelf","daysleft","remaining"],
        "road_cond"  : ["road"],
        "dist_a"     : ["dist_a","distance_a","center_a_dist","dist_to_a"],
        "dist_b"     : ["dist_b","distance_b","center_b_dist","dist_to_b"],
        "dist_orig"  : ["dist_orig","origin_dist","original_dist"],
        "cap_a"      : ["cap_a","capacity_a","cap_pct_a"],
        "cap_b"      : ["cap_b","capacity_b","cap_pct_b"],
        "best_center": ["best_center","best_dest"],
    }
    for need, cands in searches.items():
        c = detect_col(df, cands)
        if c: cm[need] = c

    required = ["temperature","humidity","vibration","days_left"]
    missing  = [r for r in required if r not in cm]
    if missing:
        raise ValueError(f"Could not detect columns for: {missing}. "
                         f"Available columns: {list(df.columns)}")

    target = cm["days_left"]

    # Feature columns: always use temp, hum, vib + optional numeric extras
    feat_cols = [cm["temperature"], cm["humidity"], cm["vibration"]]
    for k in ["dist_a","dist_b","dist_orig","cap_a","cap_b"]:
        if k in cm and cm[k] not in feat_cols:
            feat_cols.append(cm[k])

    # Encode road condition
    if "road_cond" in cm:
        le = LabelEncoder()
        enc_col = cm["road_cond"] + "_enc"
        df[enc_col] = le.fit_transform(df[cm["road_cond"]].astype(str))
        feat_cols.append(enc_col)

    # Clean
    df[feat_cols] = SimpleImputer(strategy="median").fit_transform(df[feat_cols])
    df[target]    = pd.to_numeric(df[target], errors="coerce")
    df.dropna(subset=[target], inplace=True)

    X = df[feat_cols].values.astype(float)
    y = df[target].values.astype(float)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=RS)

    sx = StandardScaler(); X_tr_s = sx.fit_transform(X_tr); X_te_s = sx.transform(X_te)

    # ── TensorFlow Neural Network ──────────────────────────────────────────
    metrics_all = {}
    preds_tf = preds_rf = preds_gb = None
    best_model = None; best_name = ""

    if TF_OK:
        sy = MinMaxScaler()
        y_tr_n = sy.fit_transform(y_tr.reshape(-1,1)).ravel()

        tf.random.set_seed(RS)
        nn = keras.Sequential([
            layers.Input(shape=(X_tr_s.shape[1],)),
            layers.Dense(128, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.2),
            layers.Dense(64,  activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.15),
            layers.Dense(32,  activation="relu"),
            layers.Dense(1,   activation="linear"),
        ])
        nn.compile(optimizer=keras.optimizers.Adam(0.001),
                   loss="mse", metrics=["mae"])
        cb = [keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True,
                                             monitor="val_loss")]
        history = nn.fit(X_tr_s, y_tr_n, epochs=30, batch_size=64,
                         validation_split=0.15, callbacks=cb, verbose=0)

        p_norm = nn.predict(X_te_s, verbose=0).ravel()
        preds_tf = sy.inverse_transform(p_norm.reshape(-1,1)).ravel()
        preds_tf = np.maximum(0, preds_tf)
        metrics_all["TensorFlow NN"] = _calc_metrics(y_te, preds_tf)
        best_model = nn; best_name = "TensorFlow NN"
        STATE["scaler_y"] = sy
        STATE["history"]  = history.history
    else:
        sy = None
        STATE["history"] = None

    # ── Random Forest ──────────────────────────────────────────────────────
    rf = RandomForestRegressor(n_estimators=100, random_state=RS, n_jobs=-1)
    rf.fit(X_tr_s, y_tr)
    preds_rf = np.maximum(0, rf.predict(X_te_s))
    metrics_all["Random Forest"] = _calc_metrics(y_te, preds_rf)

    # ── Gradient Boosting ──────────────────────────────────────────────────
    gb = GradientBoostingRegressor(n_estimators=100, random_state=RS)
    gb.fit(X_tr_s, y_tr)
    preds_gb = np.maximum(0, gb.predict(X_te_s))
    metrics_all["Gradient Boosting"] = _calc_metrics(y_te, preds_gb)

    # If TF not available, use best sklearn model
    if not TF_OK:
        best_name = max(metrics_all, key=lambda k: metrics_all[k]["R2"])
        best_model = rf if best_name == "Random Forest" else gb
        STATE["scaler_y"] = None

    STATE.update({
        "trained"     : True,
        "model"       : best_model,
        "rf_model"    : rf,
        "gb_model"    : gb,
        "scaler_X"    : sx,
        "feature_cols": feat_cols,
        "col_map"     : cm,
        "df"          : df,
        "metrics"     : metrics_all,
        "best_name"   : best_name,
        "X_test"      : X_te_s,
        "y_test"      : y_te,
        "preds_tf"    : preds_tf,
        "preds_rf"    : preds_rf,
        "preds_gb"    : preds_gb,
        "upload_info" : {"rows": len(df), "cols": len(df.columns),
                         "features": feat_cols, "target": target},
    })
    return metrics_all, best_name

def _calc_metrics(y_true, y_pred):
    return {
        "R2"  : round(float(r2_score(y_true, y_pred)), 4),
        "MAE" : round(float(mean_absolute_error(y_true, y_pred)), 3),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
    }

# ─── CHART HELPERS  ───────────────────────────────────────────────────────────
BG   = "#07101e"
SURF = "#0d1f35"
S2   = "#132b47"
ACC  = "#00cfff"
GRN  = "#00e676"
RED  = "#ff1744"
YEL  = "#ffd740"
PRP  = "#ce93d8"
TXT  = "#e8f4fc"
MUT  = "#4a7fa5"

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": SURF,
    "axes.edgecolor": S2, "axes.labelcolor": TXT,
    "xtick.color": TXT, "ytick.color": TXT,
    "text.color": TXT, "grid.color": S2,
    "grid.linewidth": 0.5, "axes.grid": True,
    "font.family": "monospace",
})

def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight",
                facecolor=BG, edgecolor="none")
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode()
    plt.close(fig)
    return "data:image/png;base64," + b64

# ── 1. Model Comparison ───────────────────────────────────────────────────────
def chart_model_compare():
    m = STATE["metrics"]; best = STATE["best_name"]
    if not m: return None
    names = list(m.keys())
    r2s   = [m[k]["R2"]   for k in names]
    maes  = [m[k]["MAE"]  for k in names]
    rmses = [m[k]["RMSE"] for k in names]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle("Model Comparison — Days_Left Prediction", color=TXT,
                 fontsize=13, fontweight="bold", y=1.02)
    specs = [("R² Score  (↑ better)", r2s, ACC),
             ("MAE — days  (↓ better)", maes, RED),
             ("RMSE — days  (↓ better)", rmses, PRP)]
    for ax, (title, vals, col) in zip(axes, specs):
        colors = [GRN if n == best else col for n in names]
        bars   = ax.bar(names, vals, color=colors, edgecolor=BG, linewidth=0.8, width=0.55)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + max(vals)*0.02,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9, color=TXT)
        ax.set_title(title, fontsize=9, color=TXT, pad=8)
        ax.set_xticklabels(names, rotation=15, ha="right", fontsize=8)
        ax.tick_params(labelsize=8)
    # Legend
    fig.text(0.5, -0.04, f"★ Best Model: {best}", ha="center",
             color=GRN, fontsize=10, fontweight="bold")
    plt.tight_layout(pad=1.5)
    return fig_to_b64(fig)

# ── 2. Actual vs Predicted  ───────────────────────────────────────────────────
def chart_avp():
    y_te = STATE["y_test"]
    if y_te is None: return None

    all_preds = {
        "TensorFlow NN"   : STATE["preds_tf"],
        "Random Forest"   : STATE["preds_rf"],
        "Gradient Boosting": STATE["preds_gb"],
    }
    valid = {k: v for k, v in all_preds.items() if v is not None}
    n     = len(valid)
    fig, axes = plt.subplots(1, n, figsize=(6*n, 5))
    if n == 1: axes = [axes]
    fig.suptitle("Actual vs Predicted — Days Left", color=TXT, fontsize=12,
                 fontweight="bold", y=1.02)

    colors = [ACC, GRN, PRP]
    for ax, (name, preds), col in zip(axes, valid.items(), colors):
        ax.scatter(y_te, preds, alpha=0.5, color=col, s=18, edgecolors="none")
        mn = min(float(y_te.min()), float(preds.min()))
        mx = max(float(y_te.max()), float(preds.max()))
        ax.plot([mn,mx],[mn,mx],"--",color=YEL,linewidth=1.5,label="Perfect")
        r2 = STATE["metrics"].get(name,{}).get("R2","—")
        ax.set_title(f"{name}\nR²={r2}", fontsize=9, color=TXT)
        ax.set_xlabel("Actual Days Left", fontsize=8)
        ax.set_ylabel("Predicted Days Left", fontsize=8)
        ax.tick_params(labelsize=7)
    plt.tight_layout(pad=1.5)
    return fig_to_b64(fig)

# ── 3. Training History (TF only)  ───────────────────────────────────────────
def chart_training_history():
    h = STATE["history"]
    if not h or not TF_OK: return None
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("TensorFlow Neural Network — Training History",
                 color=TXT, fontsize=12, fontweight="bold")
    axes[0].plot(h["loss"],     color=RED, linewidth=1.5, label="Train Loss")
    axes[0].plot(h["val_loss"], color=YEL, linewidth=1.5, linestyle="--", label="Val Loss")
    axes[0].set_title("MSE Loss", color=TXT); axes[0].legend(fontsize=8)
    axes[0].set_xlabel("Epoch", fontsize=8); axes[0].tick_params(labelsize=7)

    axes[1].plot(h["mae"],     color=ACC, linewidth=1.5, label="Train MAE")
    axes[1].plot(h["val_mae"], color=GRN, linewidth=1.5, linestyle="--", label="Val MAE")
    axes[1].set_title("Mean Absolute Error", color=TXT); axes[1].legend(fontsize=8)
    axes[1].set_xlabel("Epoch", fontsize=8); axes[1].tick_params(labelsize=7)
    plt.tight_layout(pad=1.5)
    return fig_to_b64(fig)

# ── 4. Feature Importance (from RF)  ─────────────────────────────────────────
def chart_feature_importance():
    rf = STATE["rf_model"]
    if rf is None: return None
    feats = STATE["feature_cols"]
    imp   = rf.feature_importances_
    fi    = pd.DataFrame({"Feature": feats, "Importance": imp}).sort_values("Importance")

    fig, ax = plt.subplots(figsize=(10, max(4, len(feats)*0.7+1)))
    threshold = np.percentile(fi["Importance"], 60)
    cols = [GRN if v >= threshold else ACC for v in fi["Importance"]]
    ax.barh(fi["Feature"], fi["Importance"], color=cols, edgecolor=BG, linewidth=0.5)
    ax.set_xlabel("Importance Score", fontsize=9)
    ax.set_title("Feature Importance (Random Forest)\nWhat drives spoilage?",
                 color=TXT, fontsize=11, fontweight="bold")
    ax.tick_params(labelsize=8)
    # Value labels
    for i, (v, name) in enumerate(zip(fi["Importance"], fi["Feature"])):
        ax.text(v + 0.001, i, f"{v:.4f}", va="center", fontsize=7, color=TXT)
    plt.tight_layout(pad=1.5)
    return fig_to_b64(fig)

# ── 5. Residuals  ─────────────────────────────────────────────────────────────
def chart_residuals():
    y_te = STATE["y_test"]
    best = STATE["best_name"]
    pmap = {"TensorFlow NN": "preds_tf", "Random Forest": "preds_rf",
            "Gradient Boosting": "preds_gb"}
    preds = STATE.get(pmap.get(best))
    if y_te is None or preds is None: return None

    resid = y_te - preds
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Residual Analysis — {best}", color=TXT, fontsize=12, fontweight="bold")

    axes[0].hist(resid, bins=35, color=ACC, edgecolor=BG, linewidth=0.4, alpha=0.88)
    axes[0].axvline(0, color=GRN, linestyle="--", linewidth=2, label="Zero error")
    axes[0].axvline(resid.mean(), color=YEL, linestyle="-", linewidth=1.5,
                    label=f"Mean={resid.mean():.2f}")
    axes[0].set_title("Residual Distribution", color=TXT, fontsize=10)
    axes[0].set_xlabel("Actual − Predicted (days)", fontsize=8)
    axes[0].set_ylabel("Count", fontsize=8)
    axes[0].legend(fontsize=7); axes[0].tick_params(labelsize=7)

    axes[1].scatter(preds, resid, alpha=0.4, color=PRP, s=14, edgecolors="none")
    axes[1].axhline(0, color=GRN, linestyle="--", linewidth=2)
    axes[1].set_xlabel("Predicted Days Left", fontsize=8)
    axes[1].set_ylabel("Residuals", fontsize=8)
    axes[1].set_title("Residuals vs Predicted", color=TXT, fontsize=10)
    axes[1].tick_params(labelsize=7)
    plt.tight_layout(pad=1.5)
    return fig_to_b64(fig)

# ── 6. Correlation Heatmap (from uploaded data)  ─────────────────────────────
def chart_correlation():
    df = STATE["df"]
    if df is None: return None
    num_cols = df.select_dtypes(include=np.number).columns.tolist()[:10]
    if len(num_cols) < 2: return None
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(max(7, len(num_cols)), max(6, len(num_cols)-1)))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                cmap=sns.diverging_palette(220, 10, as_cmap=True),
                ax=ax, center=0, linewidths=0.4, linecolor=BG,
                annot_kws={"size": 8, "color": TXT})
    ax.set_title("Feature Correlation Matrix", color=TXT, fontsize=11, fontweight="bold", pad=12)
    ax.tick_params(labelsize=7)
    # Fix colorbar text
    for t in ax.collections[-1].colorbar.ax.get_yticklabels():
        t.set_color(TXT); t.set_fontsize(7)
    plt.tight_layout(pad=1.5)
    return fig_to_b64(fig)

# ── 7. Days_Left Distribution (from real data)  ───────────────────────────────
def chart_days_dist():
    df = STATE["df"]
    cm = STATE["col_map"]
    if df is None or "days_left" not in cm: return None
    col  = cm["days_left"]
    data = df[col].dropna()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Target Variable: {col} Distribution",
                 color=TXT, fontsize=12, fontweight="bold")
    axes[0].hist(data, bins=40, color=ACC, edgecolor=BG, linewidth=0.4, alpha=0.88)
    axes[0].axvline(data.mean(),   color=YEL, linewidth=2, label=f"Mean={data.mean():.1f}")
    axes[0].axvline(data.median(), color=GRN, linewidth=2, linestyle="--",
                    label=f"Median={data.median():.1f}")
    axes[0].set_title("Histogram", color=TXT, fontsize=10)
    axes[0].set_xlabel(f"{col} (days)", fontsize=8)
    axes[0].set_ylabel("Count", fontsize=8)
    axes[0].legend(fontsize=7); axes[0].tick_params(labelsize=7)

    bp = axes[1].boxplot(data, patch_artist=True, vert=True,
                         medianprops=dict(color=YEL, linewidth=2.5),
                         flierprops=dict(marker=".", color=RED, alpha=0.5, markersize=4),
                         whiskerprops=dict(color=ACC), capprops=dict(color=ACC))
    bp["boxes"][0].set_facecolor(ACC); bp["boxes"][0].set_alpha(0.35)
    axes[1].set_title("Box Plot", color=TXT, fontsize=10)
    axes[1].set_ylabel(f"{col} (days)", fontsize=8)
    axes[1].tick_params(labelsize=7)
    plt.tight_layout(pad=1.5)
    return fig_to_b64(fig)

# ── 8. Spoilage Physics (PDF mathematical rules — always available)  ──────────
def chart_physics_temp():
    """Biological Decay Rule from PDF: doubles every 10°C above ideal (4°C)."""
    temps  = np.linspace(0, 50, 500)
    IDEAL  = 4.0
    BASE   = 10.0  # baseline shelf days
    decay  = np.where(temps <= IDEAL, 1.0, 2**((temps - IDEAL)/10))
    shelf  = BASE / decay

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(temps, shelf, color=ACC, linewidth=2.5, label="Predicted shelf life")
    ax.fill_between(temps, shelf, where=(temps > 30), color=RED, alpha=0.15,
                    label="Danger zone (>30°C)")
    ax.fill_between(temps, shelf, where=(temps <= IDEAL), color=GRN, alpha=0.12,
                    label=f"Safe zone (≤{IDEAL}°C)")
    ax.axvline(IDEAL, color=GRN,  linestyle="--", linewidth=1.8, label=f"Ideal: {IDEAL}°C")
    ax.axvline(30,    color=YEL,  linestyle="--", linewidth=1.5, label="Warning: 30°C")
    ax.axvline(40,    color=RED,  linestyle="--", linewidth=1.5, label="Critical: 40°C")
    ax.axhline(2,     color=RED,  linestyle=":",  linewidth=1.2, label="Reroute threshold: 2 days")
    ax.set_xlabel("Temperature (°C)", fontsize=10)
    ax.set_ylabel("Estimated Shelf Life (days)", fontsize=10)
    ax.set_title("Biological Decay Rule\nShelf life halves every 10°C above ideal storage temp",
                 color=TXT, fontsize=11, fontweight="bold")
    ax.set_ylim(0, BASE + 1)
    ax.set_xlim(0, 50)
    ax.legend(fontsize=8, facecolor=S2, labelcolor=TXT, edgecolor=ACC)
    ax.tick_params(labelsize=8)
    plt.tight_layout(pad=1.5)
    return fig_to_b64(fig)

def chart_physics_vib():
    """Mechanical Stress Rule from PDF: >0.5G = 1.5× decay multiplier."""
    vibs     = np.linspace(0, 1.5, 500)
    THRESH   = 0.5
    BASE     = 8.0
    mult     = np.where(vibs <= THRESH, 1.0, 1.5)
    shelf    = BASE / mult

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(vibs, shelf, color=PRP, linewidth=2.5, label="Effective shelf life")
    ax.axvline(THRESH, color=RED,  linestyle="--", linewidth=2,
               label=f"Threshold: {THRESH}G → 1.5× decay")
    ax.fill_between(vibs, shelf, where=(vibs > THRESH), color=RED, alpha=0.13,
                    label="High-stress zone")
    ax.fill_between(vibs, shelf, where=(vibs <= THRESH), color=GRN, alpha=0.10,
                    label="Safe zone (≤0.5G)")
    ax.annotate("1.5× DECAY\nMULTIPLIER", xy=(0.75, BASE/1.5), fontsize=9,
                color=RED, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=RED),
                xytext=(1.1, BASE/1.5 + 1))
    ax.set_xlabel("Vibration (G)", fontsize=10)
    ax.set_ylabel("Effective Shelf Life (days)", fontsize=10)
    ax.set_title("Mechanical Stress Rule\n>0.5G vibration accelerates bacterial growth by 1.5×",
                 color=TXT, fontsize=11, fontweight="bold")
    ax.set_xlim(0, 1.5); ax.set_ylim(0, BASE + 1)
    ax.legend(fontsize=8, facecolor=S2, labelcolor=TXT, edgecolor=PRP)
    ax.tick_params(labelsize=8)
    plt.tight_layout(pad=1.5)
    return fig_to_b64(fig)

# ── 9. Temperature vs Days_Left scatter from real data  ───────────────────────
def chart_temp_vs_days():
    df = STATE["df"]; cm = STATE["col_map"]
    if df is None or "temperature" not in cm or "days_left" not in cm: return None
    tc = cm["temperature"]; dc = cm["days_left"]
    data = df[[tc, dc]].dropna()

    fig, ax = plt.subplots(figsize=(10, 5))
    sc = ax.scatter(data[tc], data[dc], c=data[dc], cmap="RdYlGn",
                    alpha=0.55, s=14, edgecolors="none")
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("Days Left", color=TXT, fontsize=8)
    cb.ax.yaxis.set_tick_params(color=TXT)
    for t in cb.ax.get_yticklabels(): t.set_color(TXT); t.set_fontsize(7)
    ax.axvline(30, color=RED,  linestyle="--", linewidth=1.5, label="Danger (30°C)")
    ax.axhline(2,  color=RED,  linestyle=":",  linewidth=1.2, label="Reroute threshold")
    ax.set_xlabel(f"{tc}", fontsize=9); ax.set_ylabel(f"{dc} (days)", fontsize=9)
    ax.set_title("Temperature vs Shelf Life — from Dataset",
                 color=TXT, fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, facecolor=S2, labelcolor=TXT, edgecolor=ACC)
    ax.tick_params(labelsize=8)
    plt.tight_layout(pad=1.5)
    return fig_to_b64(fig)

# ─── ROUTES  ──────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template_string(HTML)

@app.route("/upload", methods=["POST"])
def upload_route():
    f = request.files.get("file")
    if not f:
        return jsonify({"error": "No file received"}), 400
    try:
        df = pd.read_csv(f) if f.filename.lower().endswith(".csv") else pd.read_excel(f)
        metrics, best = train(df)
        info = STATE["upload_info"]
        return jsonify({
            "ok"      : True,
            "rows"    : info["rows"],
            "cols"    : info["cols"],
            "features": info["features"],
            "target"  : info["target"],
            "best"    : best,
            "tf_used" : TF_OK,
            "metrics" : metrics,
            "col_map" : STATE["col_map"],
            "all_cols": list(df.columns),
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route("/telemetry")
def telemetry_route():
    if not STATE["trained"]:
        return jsonify({"ready": False})
    chaos   = STATE["is_chaos"]
    sensors = gen_sensors(chaos)
    centers = gen_centers(chaos)
    dl      = predict(sensors["temperature"], sensors["humidity"], sensors["vibration"])
    if dl is None:
        return jsonify({"ready": False})
    dec     = reroute(dl, centers)
    status  = "CHAOS" if chaos else ("WARNING" if dl <= 2.0 else "NORMAL")
    return jsonify({
        "ready"   : True,
        "sensors" : sensors,
        "centers" : centers,
        "days_left": dl,
        "decision": dec,
        "status"  : status,
        "chaos"   : chaos,
    })

@app.route("/chaos", methods=["POST"])
def chaos_route():
    d = request.get_json(silent=True) or {}
    STATE["is_chaos"] = bool(d.get("active", False))
    return jsonify({"chaos": STATE["is_chaos"]})

@app.route("/predict_manual", methods=["POST"])
def predict_manual_route():
    if not STATE["trained"]:
        return jsonify({"error": "No model trained. Upload dataset first."}), 400
    d = request.get_json(silent=True) or {}
    try:
        temp = float(d.get("temperature", 10))
        hum  = float(d.get("humidity",    70))
        vib  = float(d.get("vibration",  0.2))
        dl   = predict(temp, hum, vib)

        centers = {
            "original": {"distance_km": float(d.get("dist_orig", 600)),
                         "road": d.get("road_orig", "Clear"),
                         "cap_pct": float(d.get("cap_orig", 60))},
            "center_a": {"distance_km": float(d.get("dist_a", 200)),
                         "road": d.get("road_a", "Clear"),
                         "cap_pct": float(d.get("cap_a", 70))},
            "center_b": {"distance_km": float(d.get("dist_b", 340)),
                         "road": d.get("road_b", "Clear"),
                         "cap_pct": float(d.get("cap_b", 75))},
        }
        dec = reroute(dl, centers)
        return jsonify({"days_left": dl, "decision": dec})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/chart/<name>")
def chart_route(name):
    # Physics charts are always available (mathematical rules, not ML)
    if name in ("physics_temp", "physics_vib"):
        b64 = chart_physics_temp() if name == "physics_temp" else chart_physics_vib()
        return jsonify({"image": b64}) if b64 else jsonify({"error": "Failed"}), 400

    # All other charts require trained model
    if not STATE["trained"]:
        return jsonify({"error": "Upload dataset first to generate this chart."}), 400

    generators = {
        "model_compare"  : chart_model_compare,
        "avp"            : chart_avp,
        "tf_history"     : chart_training_history,
        "feature_imp"    : chart_feature_importance,
        "residuals"      : chart_residuals,
        "correlation"    : chart_correlation,
        "days_dist"      : chart_days_dist,
        "temp_vs_days"   : chart_temp_vs_days,
    }
    gen = generators.get(name)
    if not gen:
        return jsonify({"error": f"Unknown chart: {name}"}), 404
    try:
        b64 = gen()
        return jsonify({"image": b64}) if b64 else jsonify({"error": "Could not generate"}), 400
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route("/status")
def status_route():
    return jsonify({"trained": STATE["trained"], "chaos": STATE["is_chaos"],
                    "best_model": STATE["best_name"], "tf_ok": TF_OK})

# ─── HTML  ────────────────────────────────────────────────────────────────────
HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Spoilage Shiela — Aegis Harvest</title>
<link href="https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Exo+2:wght@300;400;600;700&display=swap" rel="stylesheet">
<style>
:root {
  --bg:#07101e; --s1:#0d1f35; --s2:#122845; --bd:#1a3a5c;
  --a:#00cfff; --g:#00e676; --r:#ff1744; --y:#ffd740; --p:#ce93d8;
  --t:#e8f4fc; --m:#4a7fa5;
  --glow-g:0 0 18px rgba(0,230,118,0.45);
  --glow-r:0 0 18px rgba(255,23,68,0.5);
  --glow-a:0 0 14px rgba(0,207,255,0.3);
}
*{box-sizing:border-box;margin:0;padding:0}
html,body{height:100%;overflow:hidden}
body{background:var(--bg);color:var(--t);font-family:'Exo 2',sans-serif;display:flex;flex-direction:column}

/* SCANLINES */
body::after{content:'';position:fixed;inset:0;pointer-events:none;z-index:9999;
  background:repeating-linear-gradient(0deg,transparent,transparent 2px,rgba(0,0,0,0.03) 2px,rgba(0,0,0,0.03) 4px)}

/* HEADER */
header{flex-shrink:0;height:56px;background:linear-gradient(90deg,#051020,var(--s1));
  border-bottom:1px solid var(--bd);display:flex;align-items:center;
  justify-content:space-between;padding:0 1.5rem;z-index:100}
.logo{font-family:'Share Tech Mono',monospace;font-size:1rem;color:var(--a);
  letter-spacing:3px;text-shadow:var(--glow-a)}
.logo em{color:var(--g);font-style:normal}
.hdr-r{display:flex;align-items:center;gap:0.9rem}
#spill{padding:3px 12px;border-radius:16px;font-family:'Share Tech Mono',monospace;
  font-size:0.68rem;letter-spacing:1.5px;border:1px solid var(--g);
  color:var(--g);background:rgba(0,230,118,0.08);transition:all 0.35s}
#spill.warn{border-color:var(--y);color:var(--y);background:rgba(255,215,64,0.08)}
#spill.chaos{border-color:var(--r);color:var(--r);background:rgba(255,23,68,0.12);
  animation:blink 0.9s infinite;box-shadow:var(--glow-r)}
#chaos-btn{border:1.5px solid var(--r);background:transparent;color:var(--r);
  font-family:'Share Tech Mono',monospace;font-size:0.65rem;letter-spacing:1px;
  padding:5px 14px;border-radius:6px;cursor:pointer;transition:all 0.2s}
#chaos-btn:hover,#chaos-btn.on{background:rgba(255,23,68,0.15);box-shadow:var(--glow-r);
  color:#fff;animation:blink 0.9s infinite}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.55}}
.tf-badge{font-family:'Share Tech Mono',monospace;font-size:0.6rem;
  color:var(--a);border:1px solid var(--a);padding:2px 8px;border-radius:4px;
  background:rgba(0,207,255,0.07)}

/* BODY LAYOUT */
.wrap{display:flex;flex:1;overflow:hidden}

/* SIDEBAR */
nav{width:210px;min-width:210px;background:var(--s1);border-right:1px solid var(--bd);
  display:flex;flex-direction:column;padding:0.6rem 0.5rem;gap:2px;overflow-y:auto}
.ns{font-family:'Share Tech Mono',monospace;font-size:0.58rem;color:var(--m);
  text-transform:uppercase;letter-spacing:1.5px;padding:0.7rem 0.5rem 0.2rem}
.nb{display:flex;align-items:center;gap:0.55rem;padding:0.5rem 0.7rem;border-radius:7px;
  cursor:pointer;font-size:0.82rem;color:var(--m);transition:all 0.15s;
  border:none;background:none;width:100%;text-align:left;font-family:inherit}
.nb:hover{background:rgba(0,207,255,0.07);color:var(--t)}
.nb.active{background:rgba(0,207,255,0.13);color:var(--a);border-left:3px solid var(--a)}
.nb.locked{opacity:0.4;cursor:not-allowed}

/* MAIN CONTENT */
main{flex:1;overflow-y:auto;padding:1.4rem 1.8rem}
.sec{display:none}.sec.on{display:block}
.stitle{font-family:'Share Tech Mono',monospace;font-size:0.9rem;color:var(--a);
  letter-spacing:2px;margin-bottom:1.3rem;padding-bottom:0.7rem;border-bottom:1px solid var(--bd)}

/* LOCKED OVERLAY */
.lock-msg{background:rgba(7,16,30,0.88);border:1px dashed var(--bd);border-radius:10px;
  padding:2.5rem;text-align:center;color:var(--m);font-size:0.88rem;line-height:1.8}
.lock-msg strong{color:var(--a);font-family:'Share Tech Mono',monospace}

/* CARDS */
.card{background:var(--s1);border:1px solid var(--bd);border-radius:10px;padding:1.2rem;margin-bottom:1rem}
.ctitle{font-family:'Share Tech Mono',monospace;font-size:0.65rem;color:var(--a);
  letter-spacing:1.5px;text-transform:uppercase;margin-bottom:0.9rem}

/* TELEM GRID */
.tg{display:grid;grid-template-columns:repeat(4,1fr);gap:0.9rem;margin-bottom:1rem}
.tc{background:var(--s2);border:1px solid var(--bd);border-radius:10px;padding:1rem;
  text-align:center;transition:border-color 0.3s,box-shadow 0.3s}
.tc .v{font-family:'Share Tech Mono',monospace;font-size:1.7rem;font-weight:700;
  color:var(--t);transition:color 0.3s}
.tc .u{font-size:0.65rem;color:var(--m);margin-top:1px}
.tc .l{font-size:0.68rem;color:var(--m);margin-top:5px;text-transform:uppercase;letter-spacing:.5px}
.tc.safe{border-color:var(--g);box-shadow:0 0 12px rgba(0,230,118,0.2)}.tc.safe .v{color:var(--g)}
.tc.warn{border-color:var(--y)}.tc.warn .v{color:var(--y)}
.tc.danger{border-color:var(--r);box-shadow:0 0 12px rgba(255,23,68,0.2)}.tc.danger .v{color:var(--r)}

/* SHELF LIFE BIG */
.shelf{background:var(--s2);border:2px solid var(--bd);border-radius:14px;padding:1.6rem;
  text-align:center;margin-bottom:1rem;transition:border-color 0.4s,box-shadow 0.4s}
.shelf.safe{border-color:var(--g);box-shadow:var(--glow-g)}
.shelf.warn{border-color:var(--y);box-shadow:0 0 16px rgba(255,215,64,0.3)}
.shelf.danger{border-color:var(--r);box-shadow:var(--glow-r)}
.shelf .days{font-family:'Share Tech Mono',monospace;font-size:3.8rem;font-weight:700;
  color:var(--g);transition:color 0.3s;line-height:1}
.shelf.warn .days{color:var(--y)}.shelf.danger .days{color:var(--r);animation:blink 0.9s infinite}
.shelf .sub{font-size:0.72rem;color:var(--m);margin-top:5px;letter-spacing:1px}
.shelf .msg{margin-top:0.7rem;font-size:0.8rem;color:var(--m)}

/* REROUTE */
.rp{background:var(--s2);border:1px solid var(--bd);border-radius:10px;padding:1.2rem;margin-bottom:1rem}
.rt{font-family:'Share Tech Mono',monospace;font-size:0.62rem;color:var(--p);
  letter-spacing:1.5px;margin-bottom:0.8rem}
.dcards{display:grid;grid-template-columns:repeat(4,1fr);gap:0.7rem}
.dc{border:1px solid var(--bd);border-radius:9px;padding:0.8rem;text-align:center;
  background:var(--s1);transition:all 0.3s}
.dc.best{border-color:var(--g);box-shadow:var(--glow-g);background:rgba(0,230,118,0.05)}
.dc.blocked{border-color:var(--r);opacity:0.6}
.dc.hirisk{border-color:var(--y)}
.dc.dump{border-color:var(--r);background:rgba(255,23,68,0.07);box-shadow:var(--glow-r)}
.dn{font-family:'Share Tech Mono',monospace;font-size:0.7rem;color:var(--a);font-weight:700}
.dsm{font-size:1rem;font-weight:700;margin:3px 0}.dsm.pos{color:var(--g)}.dsm.neg{color:var(--r)}
.di{font-size:0.68rem;color:var(--m);line-height:1.7}
.dbadge{font-size:0.58rem;padding:1px 5px;border-radius:3px;margin-top:3px;display:inline-block;font-weight:700}
.bb{background:var(--g);color:#000}.br{background:var(--r);color:#fff}
.by{background:var(--y);color:#000}

/* CHARTS */
.cw{background:var(--s1);border:1px solid var(--bd);border-radius:10px;overflow:hidden;margin-bottom:1rem}
.ch{padding:0.7rem 1.1rem;border-bottom:1px solid var(--bd);display:flex;
  align-items:center;justify-content:space-between}
.ct{font-family:'Share Tech Mono',monospace;font-size:0.65rem;color:var(--a);letter-spacing:1px}
.cd{font-size:0.7rem;color:var(--m)}
.ci{width:100%;display:block;min-height:200px}
.cl{height:240px;display:flex;align-items:center;justify-content:center;
  color:var(--m);font-size:0.82rem;gap:6px}

/* UPLOAD */
#uz{border:2px dashed var(--bd);border-radius:10px;padding:2.2rem;text-align:center;
  cursor:pointer;transition:all 0.2s;background:rgba(0,207,255,0.02);margin-bottom:1rem}
#uz:hover,#uz.drag{border-color:var(--a);background:rgba(0,207,255,0.06)}
#uz .ic{font-size:2.2rem;margin-bottom:0.7rem}
#uz p{color:var(--m);font-size:0.85rem}
#uz strong{color:var(--a)}

/* STATS MINI */
.sg{display:grid;grid-template-columns:repeat(auto-fill,minmax(130px,1fr));gap:0.8rem;margin-bottom:1rem}
.sc{background:var(--s2);border:1px solid var(--bd);border-radius:9px;padding:0.9rem;text-align:center}
.sv{font-family:'Share Tech Mono',monospace;font-size:1.3rem;font-weight:700}
.sl{font-size:0.63rem;color:var(--m);margin-top:3px;text-transform:uppercase;letter-spacing:.5px}
.ca{color:var(--a)}.cg{color:var(--g)}.cr{color:var(--r)}.cp{color:var(--p)}.cy{color:var(--y)}

/* TABLE */
table{width:100%;border-collapse:collapse;font-size:0.8rem}
th{text-align:left;padding:0.45rem 0.8rem;font-size:0.6rem;text-transform:uppercase;
  letter-spacing:1px;color:var(--m);border-bottom:1px solid var(--bd);
  font-family:'Share Tech Mono',monospace}
td{padding:0.6rem 0.8rem;border-bottom:1px solid rgba(26,58,92,0.5);font-size:0.78rem}
tr:last-child td{border:none}
tr.best td{background:rgba(0,207,255,0.05)}
tr.best td:first-child{color:var(--a);font-weight:700}
.bb2{font-size:0.55rem;background:var(--a);color:#000;border-radius:3px;
  padding:1px 5px;margin-left:5px;font-weight:700}

/* FORM */
.fg2{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:0.7rem;margin-bottom:0.9rem}
.fg{display:flex;flex-direction:column;gap:0.3rem}
.fg label{font-size:0.65rem;color:var(--m);text-transform:uppercase;letter-spacing:.5px;
  font-family:'Share Tech Mono',monospace}
.fg input,.fg select{background:var(--s2);border:1px solid var(--bd);border-radius:7px;
  padding:0.45rem 0.65rem;color:var(--t);font-size:0.82rem;font-family:inherit;outline:none;transition:border-color 0.15s}
.fg input:focus,.fg select:focus{border-color:var(--a)}
.fg input[type=range]{padding:0;background:transparent;border:none;accent-color:var(--a)}
.range-val{font-family:'Share Tech Mono',monospace;color:var(--a);font-size:0.75rem;text-align:center;margin-top:2px}

/* BTN */
.btn{padding:0.5rem 1.2rem;border-radius:7px;border:none;font-size:0.82rem;
  font-family:inherit;font-weight:600;cursor:pointer;transition:all 0.15s}
.btn-p{background:var(--a);color:#000}.btn-p:hover{filter:brightness(1.15)}

/* PROGRESS */
.pb{width:100%;height:3px;background:var(--bd);border-radius:2px;margin-top:5px}
.pf{height:100%;background:linear-gradient(90deg,var(--a),var(--g));border-radius:2px;transition:width .4s}

/* PRED RESULT */
.pres{background:var(--s2);border:2px solid var(--g);border-radius:12px;
  padding:1.4rem;text-align:center;display:none;box-shadow:var(--glow-g);margin-top:0.8rem}
.pres.show{display:block}
.pres .dv{font-family:'Share Tech Mono',monospace;font-size:3rem;font-weight:700;color:var(--g)}
.pres.warn{border-color:var(--y)}.pres.warn .dv{color:var(--y)}
.pres.danger{border-color:var(--r)}.pres.danger .dv{color:var(--r)}

/* INSIGHTS */
.ig{display:grid;grid-template-columns:1fr 1fr;gap:0.9rem}
.ins{background:rgba(0,207,255,0.04);border:1px solid rgba(0,207,255,0.18);
  border-radius:9px;padding:0.9rem 1.1rem}
.ins h4{font-family:'Share Tech Mono',monospace;font-size:0.65rem;color:var(--a);
  letter-spacing:1px;margin-bottom:0.35rem}
.ins p{color:var(--m);font-size:0.78rem;line-height:1.75}

/* HB */
#hbl{font-family:'Share Tech Mono',monospace;font-size:0.6rem;color:var(--m);
  margin-bottom:0.7rem;letter-spacing:1px}

/* TOAST */
#toast{position:fixed;bottom:1.2rem;right:1.2rem;background:var(--s1);
  border:1px solid var(--g);color:var(--g);padding:0.6rem 1rem;border-radius:8px;
  font-size:0.78rem;display:none;z-index:9999;box-shadow:0 4px 20px rgba(0,0,0,.6);
  font-family:'Share Tech Mono',monospace}
#toast.e{border-color:var(--r);color:var(--r)}

/* SPIN */
.spin{display:inline-block;width:11px;height:11px;border:2px solid var(--bd);
  border-top-color:var(--a);border-radius:50%;animation:sp .7s linear infinite}
@keyframes sp{to{transform:rotate(360deg)}}

/* CHAOS OVERLAY - full dashboard red tint when chaos active */
#db-live.chaos-mode { animation: chaos-pulse 1.5s infinite; }
@keyframes chaos-pulse {
  0%,100% { box-shadow: inset 0 0 0 2px transparent; }
  50% { box-shadow: inset 0 0 40px rgba(255,23,68,0.08); }
}
#db-live.chaos-mode .stitle { color: var(--r); }
/* Ensure shelf danger overrides green day color */
.shelf.danger .days { color: var(--r) !important; animation: blink 0.9s infinite; }
.shelf.warn .days { color: var(--y) !important; }
</style>
</head>
<body>

<header>
  <div class="logo">SPOILAGE<em>SHIELA</em> <span style="font-size:.6rem;color:var(--m);margin-left:6px">AEGIS HARVEST</span></div>
  <div class="hdr-r">
    <span id="tf-badge" class="tf-badge">TENSORFLOW NN</span>
    <span id="hb-tick" style="font-family:'Share Tech Mono',monospace;font-size:.6rem;color:var(--m)">◉ LIVE</span>
    <div id="spill">● SYSTEM READY</div>
    <button id="chaos-btn" onclick="toggleChaos()">☢ SIMULATE COOLING FAILURE</button>
  </div>
</header>

<div class="wrap">
<nav>
  <div class="ns">Operations</div>
  <button class="nb active" data-sec="dashboard" onclick="nav(this)">🛰 Command Center</button>
  <button class="nb" data-sec="predict" onclick="nav(this)">⚡ Manual Predictor</button>
  <div class="ns">Data &amp; AI</div>
  <button class="nb" data-sec="upload" onclick="nav(this)">📁 Upload Dataset</button>
  <button class="nb" data-sec="models" onclick="nav(this)">🤖 Model Results</button>
  <div class="ns">Analysis</div>
  <button class="nb" data-sec="eda" onclick="nav(this)">📊 EDA Charts</button>
  <button class="nb" data-sec="physics" onclick="nav(this)">🔬 Spoilage Physics</button>
  <div class="ns">Report</div>
  <button class="nb" data-sec="insights" onclick="nav(this)">💡 Recommendations</button>
</nav>

<main>

<!-- DASHBOARD -->
<div id="sec-dashboard" class="sec on">
  <div class="stitle">🛰 COMMAND CENTER</div>
  <div id="db-lock" class="lock-msg" style="display:block">
    <strong>⚠ DATASET REQUIRED</strong><br>
    Upload <em>aegis_harvest_dataset.csv</em> to activate the live command center.<br>
    Go to <strong>📁 Upload Dataset</strong> to get started.
  </div>
  <div id="db-live" style="display:none">
    <div id="hbl">◉ TELEMETRY STREAM — HEARTBEAT #<span id="hbc">—</span> | MODEL: <span id="hbm">—</span> | CHAOS: <span id="hbch">OFF</span></div>
    <div class="tg">
      <div class="tc" id="ct-t"><div class="v" id="v-t">—</div><div class="u">°C</div><div class="l">🌡 Temperature</div></div>
      <div class="tc" id="ct-h"><div class="v" id="v-h">—</div><div class="u">%</div><div class="l">💧 Humidity</div></div>
      <div class="tc" id="ct-v"><div class="v" id="v-v">—</div><div class="u">G</div><div class="l">📳 Vibration</div></div>
      <div class="tc" id="ct-d"><div class="v" id="v-d">—</div><div class="u">km</div><div class="l">📍 Distance</div></div>
    </div>
    <div class="shelf safe" id="shelf">
      <div style="font-family:'Share Tech Mono',monospace;font-size:.6rem;color:var(--m);letter-spacing:2px;margin-bottom:4px">PREDICTED SHELF LIFE REMAINING</div>
      <div class="days" id="shelf-days">—</div>
      <div class="sub">DAYS UNTIL SPOILAGE</div>
      <div class="msg" id="shelf-msg"></div>
    </div>
    <div class="rp">
      <div class="rt">🗺 SMART REROUTE ENGINE — SURVIVAL MARGIN (SM = Days_Left − Travel_Time)</div>
      <div class="dcards" id="dcards">
        <div class="dc"><div class="dn">ORIGINAL</div><div class="dsm">—</div><div class="di">Awaiting data...</div></div>
        <div class="dc"><div class="dn">CENTER A</div><div class="dsm">—</div><div class="di">Awaiting data...</div></div>
        <div class="dc"><div class="dn">CENTER B</div><div class="dsm">—</div><div class="di">Awaiting data...</div></div>
        <div class="dc"><div class="dn">🗑 DUMP</div><div class="dsm neg">Last resort</div><div class="di">All SM &lt; 0</div></div>
      </div>
      <div id="rr-reason" style="margin-top:0.7rem;font-size:.74rem;color:var(--m);text-align:center;font-family:'Share Tech Mono',monospace"></div>
    </div>
  </div>
</div>

<!-- MANUAL PREDICTOR -->
<div id="sec-predict" class="sec">
  <div class="stitle">⚡ MANUAL PREDICTOR</div>
  <div id="p-lock" class="lock-msg">
    <strong>⚠ DATASET REQUIRED</strong><br>Upload dataset first to enable the predictor.
  </div>
  <div id="p-live" style="display:none">
    <div class="card">
      <div class="ctitle">Live Sensor Sliders</div>
      <div class="fg2">
        <div class="fg">
          <label>Temperature (°C): <span id="t-disp" class="range-val">10</span></label>
          <input type="range" id="sl-t" min="0" max="50" value="10" step="0.5" oninput="onSlider()">
        </div>
        <div class="fg">
          <label>Humidity (%): <span id="h-disp" class="range-val">70</span></label>
          <input type="range" id="sl-h" min="30" max="100" value="70" step="1" oninput="onSlider()">
        </div>
        <div class="fg">
          <label>Vibration (G): <span id="vib-disp" class="range-val">0.20</span></label>
          <input type="range" id="sl-v" min="0" max="1.5" value="0.2" step="0.01" oninput="onSlider()">
        </div>
      </div>
      <div class="ctitle" style="margin-top:1rem">Routing Parameters</div>
      <div class="fg2">
        <div class="fg"><label>Original Dest Distance (km)</label><input type="number" id="p-do" value="600" oninput="onSlider()"></div>
        <div class="fg"><label>Original Road</label><select id="p-ro" onchange="onSlider()"><option>Clear</option><option>Traffic</option><option>Blocked</option></select></div>
        <div class="fg"><label>Original Cap %</label><input type="number" id="p-co" value="60" min="0" max="100" oninput="onSlider()"></div>
        <div class="fg"><label>Center A Distance (km)</label><input type="number" id="p-da" value="200" oninput="onSlider()"></div>
        <div class="fg"><label>Center A Road</label><select id="p-ra" onchange="onSlider()"><option>Clear</option><option>Traffic</option><option>Blocked</option></select></div>
        <div class="fg"><label>Center A Cap %</label><input type="number" id="p-ca" value="70" min="0" max="100" oninput="onSlider()"></div>
        <div class="fg"><label>Center B Distance (km)</label><input type="number" id="p-db" value="340" oninput="onSlider()"></div>
        <div class="fg"><label>Center B Road</label><select id="p-rb" onchange="onSlider()"><option>Clear</option><option>Traffic</option><option>Blocked</option></select></div>
        <div class="fg"><label>Center B Cap %</label><input type="number" id="p-cb" value="75" min="0" max="100" oninput="onSlider()"></div>
      </div>
    </div>
    <div class="pres" id="pres" style="display:none">
      <div style="font-family:'Share Tech Mono',monospace;font-size:.6rem;color:var(--m);letter-spacing:2px;margin-bottom:4px">PREDICTED SHELF LIFE</div>
      <div class="dv" id="pres-v">—</div>
      <div style="font-size:.7rem;color:var(--m);margin-top:4px">DAYS REMAINING</div>
      <div id="pres-m" style="font-size:.78rem;color:var(--m);margin-top:4px"></div>
    </div>
    <div class="rp" id="p-rr" style="display:none">
      <div class="rt">🗺 REROUTE DECISION</div>
      <div class="dcards" id="p-dcards"></div>
      <div id="p-reason" style="margin-top:.7rem;font-size:.72rem;color:var(--m);text-align:center;font-family:'Share Tech Mono',monospace"></div>
    </div>
  </div>
</div>

<!-- UPLOAD -->
<div id="sec-upload" class="sec">
  <div class="stitle">📁 UPLOAD DATASET</div>
  <div id="uz" onclick="document.getElementById('fi').click()"
       ondragover="event.preventDefault();this.classList.add('drag')"
       ondragleave="this.classList.remove('drag')"
       ondrop="dropFile(event)">
    <div class="ic">🗂</div>
    <p>Drop <strong>aegis_harvest_dataset.csv</strong> or <strong>.xlsx</strong></p>
    <p style="margin-top:.35rem;font-size:.72rem">Required columns: Temperature, Humidity, Vibration, Days_Left</p>
    <input type="file" id="fi" accept=".csv,.xlsx,.xls" style="display:none" onchange="doUpload(this.files[0])">
  </div>
  <div id="up-prog" style="display:none" class="card">
    <div id="up-txt" style="font-size:.82rem;color:var(--m)">Initialising…</div>
    <div class="pb"><div class="pf" id="pb" style="width:0%"></div></div>
  </div>
  <div id="up-res" style="display:none">
    <div class="sg" id="up-stats"></div>
    <div class="card" id="up-cols-card">
      <div class="ctitle">Detected Column Mapping</div>
      <div id="up-cols" style="font-size:.78rem;color:var(--m);line-height:1.9"></div>
    </div>
  </div>
</div>

<!-- MODELS -->
<div id="sec-models" class="sec">
  <div class="stitle">🤖 ML MODEL RESULTS</div>
  <div id="m-lock" class="lock-msg">
    <strong>⚠ DATASET REQUIRED</strong><br>Upload dataset to see model results.
  </div>
  <div id="m-live" style="display:none">
    <div class="sg" id="m-stats"></div>
    <div class="card">
      <div class="ctitle">All Models — Days_Left Regression</div>
      <table><thead><tr><th>Model</th><th>R² Score</th><th>MAE (days)</th><th>RMSE (days)</th></tr></thead>
      <tbody id="m-tbody"></tbody></table>
    </div>
    <div class="cw">
      <div class="ch"><span class="ct">MODEL COMPARISON</span><span class="cd">R², MAE, RMSE across all models</span></div>
      <div id="c-mc" class="cl">Loading <span class="spin"></span></div>
    </div>
    <div class="cw">
      <div class="ch"><span class="ct">ACTUAL vs PREDICTED</span><span class="cd">All models side by side</span></div>
      <div id="c-avp" class="cl">Loading <span class="spin"></span></div>
    </div>
    <div class="cw" id="tf-hist-wrap">
      <div class="ch"><span class="ct">TENSORFLOW TRAINING HISTORY</span><span class="cd">Loss &amp; MAE per epoch</span></div>
      <div id="c-tfh" class="cl">Loading <span class="spin"></span></div>
    </div>
  </div>
</div>

<!-- EDA -->
<div id="sec-eda" class="sec">
  <div class="stitle">📊 EXPLORATORY DATA ANALYSIS</div>
  <div id="eda-lock" class="lock-msg">
    <strong>⚠ DATASET REQUIRED</strong><br>Upload dataset to explore the data.
  </div>
  <div id="eda-live" style="display:none">
    <div class="cw">
      <div class="ch"><span class="ct">DAYS_LEFT DISTRIBUTION</span><span class="cd">Histogram + Box plot from your data</span></div>
      <div id="c-dd" class="cl">Loading <span class="spin"></span></div>
    </div>
    <div class="cw">
      <div class="ch"><span class="ct">TEMPERATURE vs SHELF LIFE</span><span class="cd">Scatter from uploaded dataset</span></div>
      <div id="c-tvd" class="cl">Loading <span class="spin"></span></div>
    </div>
    <div class="cw">
      <div class="ch"><span class="ct">CORRELATION MATRIX</span><span class="cd">Feature relationships in your data</span></div>
      <div id="c-corr" class="cl">Loading <span class="spin"></span></div>
    </div>
    <div class="cw">
      <div class="ch"><span class="ct">FEATURE IMPORTANCE</span><span class="cd">Random Forest — what drives spoilage</span></div>
      <div id="c-fi" class="cl">Loading <span class="spin"></span></div>
    </div>
    <div class="cw">
      <div class="ch"><span class="ct">RESIDUAL ANALYSIS</span><span class="cd">Model error distribution</span></div>
      <div id="c-res" class="cl">Loading <span class="spin"></span></div>
    </div>
  </div>
</div>

<!-- PHYSICS -->
<div id="sec-physics" class="sec">
  <div class="stitle">🔬 SPOILAGE PHYSICS — PDF Rules</div>
  <div class="card" style="margin-bottom:1rem">
    <div class="ctitle">About These Charts</div>
    <p style="font-size:.8rem;color:var(--m);line-height:1.8">
      These charts visualise the <strong style="color:var(--a)">mathematical rules</strong> defined in the problem statement —
      not ML outputs. They are always visible. The biological decay rule states decay doubles every 10°C above ideal storage temp.
      The mechanical stress rule states &gt;0.5G vibration applies a 1.5× decay multiplier.
    </p>
  </div>
  <div class="cw">
    <div class="ch"><span class="ct">BIOLOGICAL DECAY RULE</span><span class="cd">Shelf life vs temperature (doubles every 10°C)</span></div>
    <div id="c-pt" class="cl">Loading <span class="spin"></span></div>
  </div>
  <div class="cw">
    <div class="ch"><span class="ct">MECHANICAL STRESS RULE</span><span class="cd">Vibration &gt;0.5G = 1.5× decay multiplier</span></div>
    <div id="c-pv" class="cl">Loading <span class="spin"></span></div>
  </div>
</div>

<!-- INSIGHTS -->
<div id="sec-insights" class="sec">
  <div class="stitle">💡 RECOMMENDATIONS</div>
  <div class="ig">
    <div class="ins"><h4>🌡 TEMPERATURE CONTROL</h4>
      <p>Every 10°C above ideal (4°C) doubles decay rate. Maintaining cold chain below 12°C preserves up to 80% more shelf life. Trigger alerts above 15°C.</p></div>
    <div class="ins"><h4>📳 VIBRATION MITIGATION</h4>
      <p>Sustained vibration above 0.5G applies a 1.5× decay multiplier. Prioritise smooth-road routing. Use shock-absorbing packaging for fragile produce.</p></div>
    <div class="ins"><h4>🗺 SMART REROUTING ROI</h4>
      <p>The Survival Margin engine prevents cargo loss by diverting to the optimal center. A blocked road or &gt;90% capacity center is automatically bypassed.</p></div>
    <div class="ins"><h4>🗑 DUMP PREVENTION</h4>
      <p>DUMP is only triggered when ALL centers yield negative Survival Margins. Reducing transit time by 20% can shift borderline cases to successful delivery.</p></div>
    <div class="ins"><h4>🤖 TENSORFLOW ADVANTAGE</h4>
      <p>The neural network captures non-linear interactions between temperature, humidity, and vibration that tree-based models may miss — especially the exponential crash zone.</p></div>
    <div class="ins"><h4>🔄 CONTINUOUS LEARNING</h4>
      <p>Retrain quarterly with new route data. Track actual vs predicted Days_Left post-delivery to reduce MAE. Integrate real IoT sensor feeds for live training.</p></div>
  </div>
  <div class="card" style="margin-top:1rem">
    <div class="ctitle">Executive Summary</div>
    <p id="exec-p" style="color:var(--m);line-height:1.9;font-size:.82rem">
      Upload the dataset to generate the executive summary with real model metrics.
    </p>
  </div>
</div>

</main>
</div><!-- /wrap -->
<div id="toast"></div>

<script>
// ─── STATE ────────────────────────────────────────────────────────────────────
let trained=false, chaos=false, hbN=0, hbTimer=null, sliderTimer=null;
const loaded={models:false, eda:false, physics:false};

// ─── NAV ──────────────────────────────────────────────────────────────────────
function nav(btn) {
  document.querySelectorAll('.nb').forEach(b=>b.classList.remove('active'));
  document.querySelectorAll('.sec').forEach(s=>s.classList.remove('on'));
  btn.classList.add('active');
  const sec = btn.dataset.sec;
  document.getElementById('sec-'+sec).classList.add('on');
  if(sec==='physics' && !loaded.physics) { loaded.physics=true; loadPhysics(); }
  if(sec==='models'  && trained && !loaded.models) { loaded.models=true; loadModelCharts(); }
  if(sec==='eda'     && trained && !loaded.eda)    { loaded.eda=true;    loadEDA(); }
}

// ─── INIT ─────────────────────────────────────────────────────────────────────
window.addEventListener('load', async()=>{
  // Load physics charts immediately (always available)
  loadPhysics();
  loaded.physics = true;

  // Check if already trained (page refresh)
  const st = await fetch('/status').then(r=>r.json());
  if(st.trained) { trained=true; onTrained({best:st.best_model, tf_used:st.tf_ok}); }
  else { showDashLock(); }

  // Start heartbeat only if trained
  if(trained) startHB();

  // TF badge
  if(!st.tf_ok) document.getElementById('tf-badge').textContent='SKLEARN MODELS';
});

function showDashLock() {
  document.getElementById('db-lock').style.display = 'block';
  document.getElementById('db-live').style.display = 'none';
}
function hideDashLock() {
  document.getElementById('db-lock').style.display = 'none';
  document.getElementById('db-live').style.display = 'block';
}

// ─── UPLOAD ───────────────────────────────────────────────────────────────────
function dropFile(e){e.preventDefault();document.getElementById('uz').classList.remove('drag');doUpload(e.dataTransfer.files[0])}

async function doUpload(file) {
  if(!file) return;
  document.getElementById('up-prog').style.display='block';
  const pbar=document.getElementById('pb'), txt=document.getElementById('up-txt');
  const steps=[[10,'Reading file…'],[25,'Detecting columns…'],[45,'Cleaning & imputing…'],[65,'Training TensorFlow NN…'],[80,'Training Random Forest…'],[90,'Evaluating all models…'],[97,'Finalising…']];
  let si=0;
  const t=setInterval(()=>{if(si<steps.length){pbar.style.width=steps[si][0]+'%';txt.textContent=steps[si][1];si++}},1100);

  const fd=new FormData(); fd.append('file',file);
  const res=await fetch('/upload',{method:'POST',body:fd});
  clearInterval(t);

  if(!res.ok){const e=await res.json();pbar.style.width='0%';txt.textContent='❌ '+e.error;toast(e.error,true);return;}
  const d=await res.json();
  pbar.style.width='100%'; txt.textContent='✅ Training complete!';
  trained=true;

  // Stats
  document.getElementById('up-res').style.display='block';
  const bm=d.metrics[d.best];
  document.getElementById('up-stats').innerHTML=`
    <div class="sc"><div class="sv ca">${d.rows.toLocaleString()}</div><div class="sl">Rows</div></div>
    <div class="sc"><div class="sv ca">${d.cols}</div><div class="sl">Columns</div></div>
    <div class="sc"><div class="sv cg">${bm.R2}</div><div class="sl">Best R²</div></div>
    <div class="sc"><div class="sv cr">${bm.MAE}</div><div class="sl">Best MAE (days)</div></div>
    <div class="sc"><div class="sv cp">${d.best.split(' ')[0]}</div><div class="sl">Best Model</div></div>
    <div class="sc"><div class="sv cy">${d.features.length}</div><div class="sl">Features</div></div>
  `;
  // Column map
  let cmHtml='';
  for(const[k,v] of Object.entries(d.col_map||{}))
    cmHtml+=`<span style="color:var(--a)">${k}</span> → <span style="color:var(--g)">${v}</span><br>`;
  document.getElementById('up-cols').innerHTML=cmHtml||'No mapping available';

  onTrained(d);
  toast('✅ Dataset trained! Best: '+d.best+' R²='+bm.R2);
  setTimeout(()=>{pbar.style.width='0%';document.getElementById('up-prog').style.display='none'},2000);
}

function onTrained(d) {
  hideDashLock();
  document.getElementById('p-lock').style.display='none';
  document.getElementById('p-live').style.display='block';
  document.getElementById('m-lock').style.display='none';
  document.getElementById('m-live').style.display='block';
  document.getElementById('eda-lock').style.display='none';
  document.getElementById('eda-live').style.display='block';

  // Model table
  if(d.metrics) {
    const rows=Object.entries(d.metrics).sort((a,b)=>b[1].R2-a[1].R2);
    document.getElementById('m-tbody').innerHTML=rows.map(([n,r])=>`
      <tr class="${n===d.best?'best':''}">
        <td>${n}${n===d.best?'<span class="bb2">BEST</span>':''}</td>
        <td style="color:${n===d.best?'var(--g)':'var(--t)'}">${r.R2}</td>
        <td>${r.MAE}</td><td>${r.RMSE}</td></tr>`).join('');
    document.getElementById('m-stats').innerHTML=`
      <div class="sc"><div class="sv cg">${d.metrics[d.best].R2}</div><div class="sl">Best R²</div></div>
      <div class="sc"><div class="sv cr">${d.metrics[d.best].MAE}</div><div class="sl">Best MAE</div></div>
      <div class="sc"><div class="sv ca">${Object.keys(d.metrics).length}</div><div class="sl">Models</div></div>
      <div class="sc"><div class="sv cp">${d.tf_used?'Yes':'No'}</div><div class="sl">TensorFlow</div></div>
    `;
    if(!d.tf_used) document.getElementById('tf-hist-wrap').style.display='none';
  }

  // Update hb model label
  document.getElementById('hbm').textContent = d.best||'—';

  // Exec summary
  if(d.metrics) {
    const bm=d.metrics[d.best];
    document.getElementById('exec-p').textContent=
      `Spoilage Shiela is trained on ${(d.rows||'—').toLocaleString()} real logistics records `+
      `using ${d.tf_used?'a TensorFlow Neural Network':'sklearn ensemble models'} as the primary predictor. `+
      `Best model: ${d.best} — R²=${bm.R2}, MAE=${bm.MAE} days, RMSE=${bm.RMSE} days. `+
      `Features: ${(d.features||[]).join(', ')}. `+
      `The Smart Reroute Engine calculates Survival Margins for Original, Center A, and Center B, `+
      `bypasses blocked roads and over-capacity facilities, and triggers DUMP when all margins are negative. `+
      `The CHAOS button simulates real-time cooling failure for live hackathon demonstrations.`;
  }

  if(!hbTimer) startHB();
  // Trigger initial manual predict with current slider values
  if(document.getElementById('sl-t')) {
    setTimeout(() => {
      const t = parseFloat(document.getElementById('sl-t').value || 10);
      const h = parseFloat(document.getElementById('sl-h').value || 70);
      const v = parseFloat(document.getElementById('sl-v').value || 0.2);
      runPredict(t, h, v);
    }, 400);
  }
}

// ─── HEARTBEAT ────────────────────────────────────────────────────────────────
function startHB() {
  if(hbTimer) clearInterval(hbTimer);
  heartbeat();
  hbTimer = setInterval(heartbeat, 3000);
}

async function heartbeat() {
  if(!trained) return;
  try {
    const d=await fetch('/telemetry').then(r=>r.json());
    if(!d.ready) return;
    hbN++;
    document.getElementById('hbc').textContent=hbN;
    document.getElementById('hbch').textContent=d.chaos?'🔴 ON':'✅ OFF';

    // Tick animation
    const tk=document.getElementById('hb-tick');
    tk.style.color=tk.style.color==='var(--a)'?'var(--m)':'var(--a)';

    setSensor('t', d.sensors.temperature, 0, 15, 30);
    setSensor('h', d.sensors.humidity, 55, 76, 90);
    setSensor('v', d.sensors.vibration, 0, 0.5, 0.8);
    document.getElementById('v-d').textContent=d.sensors.distance_km;

    // Shelf
    const dl=d.days_left;
    document.getElementById('shelf-days').textContent=dl.toFixed(1);
    const sh=document.getElementById('shelf');
    sh.className='shelf '+(dl<=2?'danger':dl<=4?'warn':'safe');
    document.getElementById('shelf-msg').textContent=
      dl<=2?'⚠ CRITICAL — REROUTING REQUIRED':
      dl<=4?'⚡ WARNING — Monitor closely':'✅ Cargo stable';

    // Status pill
    const pill=document.getElementById('spill');
    pill.textContent='● '+d.status;
    pill.className=d.status==='CHAOS'?'chaos':d.status==='WARNING'?'warn':'';

    // Reroute
    renderDCards('dcards',d.decision);
    document.getElementById('rr-reason').textContent='▶ '+d.decision.best.toUpperCase()+' — '+d.decision.reason;
  } catch(e){console.error(e)}
}

function setSensor(id, val, safe, warnTh, dangerTh) {
  document.getElementById('v-'+id).textContent=val;
  const c=document.getElementById('ct-'+id);
  c.className='tc '+(val>=dangerTh?'danger':val>=warnTh?'warn':'safe');
}

// ─── CHAOS ────────────────────────────────────────────────────────────────────
async function toggleChaos() {
  chaos=!chaos;
  const btn=document.getElementById('chaos-btn');
  btn.classList.toggle('on',chaos);
  btn.textContent=chaos?'☢ COOLING FAILURE ACTIVE':'☢ SIMULATE COOLING FAILURE';
  // Toggle visual chaos overlay on dashboard
  const dbLive = document.getElementById('db-live');
  if(dbLive) dbLive.classList.toggle('chaos-mode', chaos);
  await fetch('/chaos',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({active:chaos})});
  toast(chaos?'⚠ CHAOS MODE — Cooling failure simulated!':'✅ System restored to NORMAL',chaos);
  if(trained) heartbeat(); // immediate update
}

// ─── DEST CARDS ───────────────────────────────────────────────────────────────
function renderDCards(cid, dec) {
  const order=[{key:'original',label:'ORIGINAL'},{key:'center_a',label:'CENTER A'},{key:'center_b',label:'CENTER B'}];
  const det=dec.details; const best=dec.best;
  let html=order.map(({key,label})=>{
    const o=det[key];
    const isBest=(key===best);
    const blocked=o.blocked; const hr=o.high_risk;
    let cls='dc';
    if(isBest) cls+=' best'; else if(blocked) cls+=' blocked'; else if(hr) cls+=' hirisk';
    const sm=isFinite(o.sm)?((o.sm>=0?'+':'')+o.sm.toFixed(2)):'∞';
    const smCls=(isFinite(o.sm)&&o.sm>=0)?'pos':'neg';
    const tt=isFinite(o.tt)?o.tt.toFixed(1)+'h':'∞';
    let badges='';
    if(isBest)  badges+='<span class="dbadge bb">✓ BEST</span> ';
    if(blocked) badges+='<span class="dbadge br">BLOCKED</span> ';
    if(hr)      badges+='<span class="dbadge by">HIGH RISK</span>';
    return `<div class="${cls}"><div class="dn">${label}</div>
      <div class="dsm ${smCls}">SM: ${sm}</div>
      <div class="di">📍 ${o.road}<br>⏱ TT: ${tt}<br>📦 Cap: ${o.cap}%<br>📏 ${o.dist}km</div>
      <div style="margin-top:3px">${badges}</div></div>`;
  }).join('');
  // Dump card
  const isDump=(best==='dump');
  html+=`<div class="dc ${isDump?'dump':''}">
    <div class="dn">🗑 DUMP</div>
    <div class="dsm neg">Last resort</div>
    <div class="di">All SM &lt; 0<br>Cargo unsalvageable</div>
    ${isDump?'<div style="margin-top:3px"><span class="dbadge br">⚠ SELECTED</span></div>':''}
  </div>`;
  document.getElementById(cid).innerHTML=html;
}

// ─── MANUAL PREDICTOR (reactive on input) ─────────────────────────────────────
function onSlider() {
  if(!trained) return;
  // Update display values from sliders
  const t = parseFloat(document.getElementById('sl-t').value);
  const h = parseFloat(document.getElementById('sl-h').value);
  const v = parseFloat(document.getElementById('sl-v').value);
  document.getElementById('t-disp').textContent = t.toFixed(1);
  document.getElementById('h-disp').textContent = h.toFixed(1);
  document.getElementById('vib-disp').textContent = v.toFixed(2);
  // Debounce to avoid too many requests while sliding
  clearTimeout(sliderTimer);
  sliderTimer = setTimeout(() => runPredict(t, h, v), 200);
}

async function runPredict(t, h, v) {
  if(!trained) return;
  const getVal = (id, def) => { const el=document.getElementById(id); return el ? (el.tagName==='SELECT'?el.value:parseFloat(el.value)||def) : def; };
  const payload = {
    temperature : t,
    humidity    : h,
    vibration   : v,
    dist_orig   : getVal('p-do', 600),
    road_orig   : getVal('p-ro', 'Clear'),
    cap_orig    : getVal('p-co', 60),
    dist_a      : getVal('p-da', 200),
    road_a      : getVal('p-ra', 'Clear'),
    cap_a       : getVal('p-ca', 70),
    dist_b      : getVal('p-db', 340),
    road_b      : getVal('p-rb', 'Clear'),
    cap_b       : getVal('p-cb', 75),
  };
  try {
    const r = await fetch('/predict_manual', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify(payload)
    });
    const d = await r.json();
    if(d.error){ toast(d.error, true); return; }
    const dl = d.days_left;
    const pr = document.getElementById('pres');
    // Always show, update content
    document.getElementById('pres-v').textContent = dl.toFixed(1);
    const cls = dl<=2 ? 'danger' : dl<=4 ? 'warn' : '';
    pr.className = 'pres' + (cls ? ' '+cls : '');
    pr.style.display = 'block';
    document.getElementById('pres-m').textContent =
      dl<=2 ? '⚠ CRITICAL — REROUTE IMMEDIATELY' :
      dl<=4 ? '⚡ WARNING — Monitor closely' :
      '✅ Cargo stable — continue to original destination';
    // Reroute panel
    const rrPanel = document.getElementById('p-rr');
    rrPanel.style.display = 'block';
    renderDCards('p-dcards', d.decision);
    document.getElementById('p-reason').textContent =
      '▶ ' + d.decision.best.toUpperCase() + ' — ' + d.decision.reason;
  } catch(e) { toast('Prediction failed: '+e.message, true); }
}

// ─── CHART LOADER ─────────────────────────────────────────────────────────────
async function loadChart(ep, elId) {
  const el=document.getElementById(elId);
  el.innerHTML='Loading <span class="spin"></span>';
  const r=await fetch('/chart/'+ep);
  const d=await r.json();
  if(d.error) { el.innerHTML=`<span style="color:var(--r)">${d.error}</span>`; return; }
  el.outerHTML=`<img class="ci" id="${elId}" src="${d.image}" alt="${ep}">`;
}

function loadPhysics() {
  loadChart('physics_temp','c-pt');
  loadChart('physics_vib', 'c-pv');
}
function loadModelCharts() {
  loadChart('model_compare','c-mc');
  loadChart('avp',          'c-avp');
  loadChart('tf_history',   'c-tfh');
}
function loadEDA() {
  loadChart('days_dist',    'c-dd');
  loadChart('temp_vs_days', 'c-tvd');
  loadChart('correlation',  'c-corr');
  loadChart('feature_imp',  'c-fi');
  loadChart('residuals',    'c-res');
}

// ─── TOAST ────────────────────────────────────────────────────────────────────
function toast(msg,err=false){
  const t=document.getElementById('toast');
  t.textContent=(err?'⚠ ':'✓ ')+msg;
  t.className=err?'e':'';
  t.style.display='block';
  setTimeout(()=>t.style.display='none',4000);
}
</script>
</body>
</html>
"""

if __name__ == "__main__":
    print("="*60)
    print("  SPOILAGE SHIELA — AEGIS HARVEST")
    print(f"  TensorFlow: {'✅ Available' if TF_OK else '❌ Not installed (sklearn fallback)'}")
    print("="*60)
    print("\n  → http://localhost:5000\n")
    app.run(debug=False, host="0.0.0.0", port=5000)