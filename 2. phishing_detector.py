import os
import re
import ssl
import subprocess
import sys
import time
import urllib.request
from urllib.parse import urlparse
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# 1. Load local CSV instantly (0.05s) — fetches from UCI only if missing
if not os.path.exists("phiusiil_dataset_sample.csv"):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ucimlrepo"])
    from ucimlrepo import fetch_ucirepo
    phiusiil = fetch_ucirepo(id=967)
    full_df = phiusiil.data.features.copy()
    full_df['label'] = phiusiil.data.targets.values.ravel()
    sample_df, _ = train_test_split(full_df, train_size=15000, random_state=42, stratify=full_df['label'])
    sample_df.to_csv("phiusiil_dataset_sample.csv", index=False)

df = pd.read_csv("phiusiil_dataset_sample.csv")
X = df.drop(columns=["label"])
y = df["label"].values
urls = X['URL']
print(f"Loaded dataset instantly: {X.shape[0]} rows, {X.shape[1]} features.\n")

# 2. Preprocessing & 80/20 Stratified Split
non_numeric_cols = X.select_dtypes(include=['object']).columns.tolist()
X_numeric = X.drop(columns=non_numeric_cols).fillna(0)

X_train, X_test, y_train, y_test, urls_train, urls_test = train_test_split(
    X_numeric, y, urls, test_size=0.20, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Train & Evaluate All 4 Models (~2 seconds total)
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "Support Vector Machine (Linear SVM)": LinearSVC(max_iter=2000, random_state=42)
}

results = []
rf_full = None
print("=" * 80)
for name, model in models.items():
    start = time.time()
    if "Logistic" in name or "SVM" in name:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
    elapsed = time.time() - start

    if name == "Random Forest":
        rf_full = model

    acc = accuracy_score(y_test, y_pred) * 100
    prec = precision_score(y_test, y_pred) * 100
    rec = recall_score(y_test, y_pred) * 100
    f1 = f1_score(y_test, y_pred) * 100
    cm = confusion_matrix(y_test, y_pred)

    results.append({
        "Model": name,
        "Accuracy (%)": round(acc, 4),
        "Precision (%)": round(prec, 4),
        "Recall (%)": round(rec, 4),
        "F1-Score (%)": round(f1, 4),
        "Time (s)": round(elapsed, 2)
    })
    print(f"{name} -> Acc: {acc:.4f}%, Prec: {prec:.4f}%, Rec: {rec:.4f}%, F1: {f1:.4f}%, Time: {elapsed:.2f}s")
    print(f"Confusion Matrix:\n{cm}\n")

print("=" * 80)
print("FINAL MODEL COMPARISON SUMMARY:")
print(pd.DataFrame(results).to_string(index=False))

# 4. Zero-Shortcut Unseen Test-Set Verification (All 50 Features)
print("\n" + "=" * 80)
print("UNSEEN TEST-SET VERIFICATION (FULL 50 FEATURES — RANDOM FOREST)")
print("=" * 80)
sample_indices = list(X_test[y_test == 0].index[:3]) + list(X_test[y_test == 1].index[:3])
for idx in sample_indices:
    row_feats = X_test.loc[[idx]]
    true_lbl = "LEGITIMATE" if y_test[X_test.index.get_loc(idx)] == 1 else "PHISHING"
    pred_val = rf_full.predict(row_feats).item()
    pred_lbl = "LEGITIMATE" if pred_val == 1 else "PHISHING"
    conf = rf_full.predict_proba(row_feats).max().item() * 100
    print(f"URL: {urls_test.loc[idx]}")
    print(f"  -> True Label: {true_lbl} | Predicted: {pred_lbl} (Confidence: {conf:.2f}%)\n")

# 5. Live External URL Analyzer (14 Structural URL + HTML Features)
LIVE_FEATURE_COLUMNS = [
    'IsDomainIP', 'IsHTTPS', 'LineOfCode', 'HasTitle',
    'HasFavicon', 'HasDescription', 'HasSubmitButton',
    'HasHiddenFields', 'HasPasswordField', 'HasCopyrightInfo',
    'NoOfImage', 'NoOfCSS', 'NoOfJS', 'NoOfExternalRef'
]
rf_live = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_live.fit(X_train[LIVE_FEATURE_COLUMNS], y_train)

def extract_website_features(url: str) -> pd.DataFrame:
    if not url.startswith(('http://', 'https://')):
        url = 'https://' + url
    parsed = urlparse(url)
    domain = parsed.netloc.split(':')[0]
    is_ip = 1 if re.match(r'^\d{1,3}(\.\d{1,3}){3}$', domain) else 0
    is_https = 1 if parsed.scheme == 'https' else 0

    html = ""
    try:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=5, context=ctx) as resp:
            html = resp.read().decode('utf-8', errors='ignore')
    except Exception:
        html = ""

    html_lower = html.lower()
    return pd.DataFrame([{
        'IsDomainIP': is_ip,
        'IsHTTPS': is_https,
        'LineOfCode': len(html.splitlines()),
        'HasTitle': 1 if '<title' in html_lower and '</title>' in html_lower else 0,
        'HasFavicon': 1 if 'rel="icon"' in html_lower or "rel='icon'" in html_lower or 'shortcut icon' in html_lower else 0,
        'HasDescription': 1 if 'name="description"' in html_lower or "name='description'" in html_lower else 0,
        'HasSubmitButton': 1 if 'type="submit"' in html_lower or "type='submit'" in html_lower or '<button' in html_lower else 0,
        'HasHiddenFields': 1 if 'type="hidden"' in html_lower or "type='hidden'" in html_lower else 0,
        'HasPasswordField': 1 if 'type="password"' in html_lower or "type='password'" in html_lower else 0,
        'HasCopyrightInfo': 1 if '©' in html_lower or '&copy;' in html_lower or 'copyright' in html_lower else 0,
        'NoOfImage': html_lower.count('<img'),
        'NoOfCSS': html_lower.count('stylesheet'),
        'NoOfJS': html_lower.count('<script'),
        'NoOfExternalRef': html_lower.count('http://') + html_lower.count('https://')
    }])

print("=" * 80)
print("LIVE EXTERNAL URL CHECKER (Enter any URL below or type 'exit' to stop)")
print("=" * 80)
while True:
    user_url = input("Enter URL to check: ").strip()
    if user_url.lower() in ("exit", "quit"):
        print("Finished!")
        break
    if user_url:
        feats = extract_website_features(user_url)
        pred = rf_live.predict(feats).item()
        proba = rf_live.predict_proba(feats)
        phish_conf = proba[0][0].item() * 100
        legit_conf = proba[0][1].item() * 100
        if pred == 0:
            print(f"-> WARNING: PHISHING WEBSITE DETECTED! (Phishing Confidence: {phish_conf:.2f}%)\n")
        else:
            print(f"-> SAFE: LEGITIMATE WEBSITE (Legitimate Confidence: {legit_conf:.2f}%)\n")
