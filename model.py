"""THREATIX AI engines: dataset loading, training, prediction, indicators, Gemini."""
from __future__ import annotations

import csv
import json
import random
import re
import sys
from datetime import datetime, timezone
from urllib.parse import urlparse

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, MaxAbsScaler, StandardScaler
from sklearn.svm import LinearSVC

import config

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


class ModelUnavailable(Exception):
    """Raised when an engine has no trained artifact or cannot score the input."""


class DatasetError(Exception):
    """Raised when a dataset is missing or does not match expectations."""


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def risk_level(score: float) -> str:
    return "Low" if score < 30 else "Medium" if score < 60 else "High" if score < 85 else "Critical"


def discover(engine: str) -> list:
    spec = config.ENGINES[engine]
    out = []
    for p in sorted(config.DATASET_DIR.glob("**/*.csv")):
        s = p.stem.lower()
        if any(k in s for k in spec["include"]) and not any(k in s for k in spec["exclude"]):
            out.append(p)
    return out


def read_csv(path) -> tuple[list, list]:
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def find_col(cols: list, candidates: list):
    low = {c.strip().lower(): c for c in cols}
    for cand in candidates:
        if cand in low:
            return low[cand]
    return None


def _split(X, y):
    try:
        return train_test_split(X, y, test_size=config.TEST_SIZE,
                                random_state=config.RANDOM_STATE, stratify=y)
    except ValueError:
        return train_test_split(X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE)


def _cap(X: list, y: list, notes: list):
    if len(X) <= config.MAX_TRAIN_ROWS:
        return X, y
    idx = random.Random(config.RANDOM_STATE).sample(range(len(X)), config.MAX_TRAIN_ROWS)
    notes.append(f"Randomly sampled {config.MAX_TRAIN_ROWS:,} of {len(X):,} rows for training speed.")
    return [X[i] for i in idx], [y[i] for i in idx]


def _coef(clf):
    if isinstance(clf, CalibratedClassifierCV):
        ests = [getattr(c, "estimator", None) or getattr(c, "base_estimator", None)
                for c in clf.calibrated_classifiers_]
        cs = [e.coef_ for e in ests if e is not None and hasattr(e, "coef_")]
        return sum(cs) / len(cs) if cs else None
    if hasattr(clf, "coef_"):
        return clf.coef_
    if hasattr(clf, "feature_log_prob_"):
        return clf.feature_log_prob_[1:2] - clf.feature_log_prob_[0:1]
    return None


def evaluate(pipe, X_te, y_te, labels: list, pos: str | None) -> dict:
    pred = pipe.predict(X_te)
    rep = classification_report(y_te, pred, labels=labels, output_dict=True, zero_division=0)
    return {
        "accuracy": rep["accuracy"],
        "macro_precision": rep["macro avg"]["precision"],
        "macro_recall": rep["macro avg"]["recall"],
        "macro_f1": rep["macro avg"]["f1-score"],
        "weighted_f1": rep["weighted avg"]["f1-score"],
        "recall_pos": rep.get(pos, {}).get("recall", 0.0) if pos else 0.0,
        "per_class": {l: rep[l] for l in labels if l in rep},
        "confusion_matrix": confusion_matrix(y_te, pred, labels=labels).tolist(),
        "labels": labels,
        "test_size": len(y_te),
    }


def compare_and_save(engine: str, candidates: dict, X, y, base_meta: dict, pos: str | None) -> dict:
    labels = sorted(set(y))
    if len(labels) < 2:
        raise DatasetError(f"Need at least 2 classes, found: {labels}")
    X_tr, X_te, y_tr, y_te = _split(X, y)
    results, best, best_key = [], None, None
    for name, pipe in candidates.items():
        try:
            pipe.fit(X_tr, y_tr)
            m = evaluate(pipe, X_te, y_te, labels, pos)
        except Exception as exc:
            results.append({"model": name, "error": str(exc)[:200]})
            continue
        m["model"] = name
        results.append(m)
        key = (m["macro_f1"], m["recall_pos"])
        if best_key is None or key > best_key:
            best, best_key, best_m = pipe, key, m
    if best is None:
        errs = "; ".join(f"{r['model']}: {r.get('error','')}" for r in results)
        raise DatasetError(f"All candidate models failed to train. Details: {errs}")
    meta = {**base_meta, "engine": engine, "trained_at": now_iso(), "selected": best_m["model"],
            "selection_rule": "highest macro-F1 on held-out test set; ties broken by phishing recall",
            "comparison": results, "metrics": best_m, "labels": labels,
            "train_rows": len(y_tr), "test_rows": len(y_te),
            "split": f"stratified {int((1-config.TEST_SIZE)*100)}/{int(config.TEST_SIZE*100)}, seed {config.RANDOM_STATE}"}
    joblib.dump({"pipeline": best, "meta": meta}, config.ENGINES[engine]["artifact"])
    return meta


_ARTIFACTS: dict = {}


def load_artifact(engine: str, refresh: bool = False) -> dict:
    if refresh:
        _ARTIFACTS.pop(engine, None)
    if engine not in _ARTIFACTS:
        path = config.ENGINES[engine]["artifact"]
        if not path.exists():
            raise ModelUnavailable(f"{config.ENGINES[engine]['title']} model is not trained yet.")
        try:
            _ARTIFACTS[engine] = joblib.load(path)
        except Exception as exc:
            raise ModelUnavailable(f"Could not load {path.name}: {exc}") from exc
    return _ARTIFACTS[engine]


def engine_status(engine: str) -> dict:
    files = discover(engine)
    try:
        meta = load_artifact(engine)["meta"]
        return {"state": "ready", "meta": meta, "files": [f.name for f in files]}
    except ModelUnavailable as exc:
        return {"state": "missing", "error": str(exc), "files": [f.name for f in files]}

# --------------------------------------------------------------------------- #
# ENGINE 1 - Email (TF-IDF + LR / NB / Linear SVM)
# --------------------------------------------------------------------------- #
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
_MAIL_RE = re.compile(r"\S+@\S+\.\S+")


def normalize_text(text: str) -> str:
    t = (text or "").lower()
    t = _URL_RE.sub(" urltoken ", t)
    t = _MAIL_RE.sub(" emailtoken ", t)
    t = t.replace("$", " dollarsign ").replace("!", " exclaimmark ")
    t = re.sub(r"\d+", " numtoken ", t)
    return re.sub(r"\s+", " ", t).strip()


def _tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(preprocessor=normalize_text, ngram_range=(1, 2), min_df=2,
                           max_features=100000, sublinear_tf=True)


EMAIL_POS = {"1", "spam", "phishing", "phishing email", "phish", "malicious", "fraud"}
EMAIL_NEG = {"0", "ham", "legitimate", "safe", "safe email", "not spam", "legit", "benign"}


def load_email_dataset():
    files = discover("email")
    if not files:
        raise DatasetError("No email CSV found in dataset/. Name it so it contains 'email' (e.g. phishing_emails.csv).")
    texts, labels, report = [], [], {"files": [], "notes": []}
    raw = missing = unmapped = 0
    for p in files:
        cols, rows = read_csv(p)
        tcol = find_col(cols, ["text", "email text", "email_text", "body", "text_combined", "message", "content", "email"])
        lcol = find_col(cols, ["label", "email type", "email_type", "class", "target", "type", "spam"])
        report["files"].append({"file": p.name, "columns": cols, "rows": len(rows), "text_col": tcol, "label_col": lcol})
        if not tcol or not lcol:
            report["notes"].append(f"{p.name}: skipped - could not identify text/label columns in {cols}.")
            continue
        for r in rows:
            raw += 1
            t, l = (r.get(tcol) or "").strip(), (r.get(lcol) or "").strip().lower()
            if not t or not l:
                missing += 1
                continue
            if l in EMAIL_POS:
                lab = "phishing"
            elif l in EMAIL_NEG:
                lab = "legitimate"
            else:
                unmapped += 1
                continue
            texts.append(t)
            labels.append(lab)
    seen, X, y = set(), [], []
    for t, l in zip(texts, labels):
        k = (t, l)
        if k not in seen:
            seen.add(k)
            X.append(t)
            y.append(l)
    report.update(raw_rows=raw, missing_dropped=missing, unmapped_label_dropped=unmapped,
                  duplicates_removed=len(texts) - len(X), final_rows=len(X),
                  class_distribution={c: y.count(c) for c in sorted(set(y))})
    report["notes"].append("Label mapping assumed: 1/spam/phishing -> phishing; 0/ham/safe -> legitimate.")
    return X, y, report


def train_email() -> dict:
    X, y, rep = load_email_dataset()
    X, y = _cap(X, y, rep["notes"])
    cands = {
        "Logistic Regression": Pipeline([("tfidf", _tfidf()), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))]),
        "Multinomial Naive Bayes": Pipeline([("tfidf", _tfidf()), ("clf", MultinomialNB())]),
        "Linear SVM (calibrated)": Pipeline([("tfidf", _tfidf()), ("clf", CalibratedClassifierCV(LinearSVC(class_weight="balanced", dual="auto"), cv=3))]),
    }
    limits = ["Trained on historical emails; new phishing styles may be missed.",
              "'Suspicious' is an uncertainty band on the phishing probability, not a trained class.",
              "Dataset class balance and source mix can bias predictions."]
    return compare_and_save("email", cands, X, y,
                            {"dataset": rep, "features": "TF-IDF unigrams+bigrams on normalised text", "limitations": limits}, "phishing")


EMAIL_RULES = [
    ("Urgent or threatening language", r"\b(urgent(ly)?|immediately|act now|within \d+ hours?|final notice|suspended|will be (closed|locked|terminated)|expires? (today|soon))\b",
     "Pressure to act quickly is a common social-engineering tactic.", "medium"),
    ("Credential or OTP request", r"\b(password|passcode|otp|one[- ]time (password|code)|pin number|cvv|security code|login details)\b",
     "Legitimate services rarely ask you to send secrets by email or message.", "high"),
    ("Payment or financial request", r"\b(wire transfer|bank account|gift card|bitcoin|payment (failed|required|due)|invoice attached|refund|claim your (prize|reward))\b",
     "Unexpected payment or reward requests are typical of fraud.", "high"),
    ("Account verification pressure", r"\b(verify your (account|identity)|confirm your (account|identity|details)|update your (account|billing|payment)|unusual (activity|sign[- ]in))\b",
     "Fake 'verification' prompts are used to harvest logins.", "high"),
    ("Suspicious attachment reference", r"\b\w+\.(exe|scr|zip|js|vbs|iso|docm|xlsm)\b|enable (macros|content)",
     "Executable or macro-enabled attachments can deliver malware.", "high"),
    ("Generic greeting", r"\b(dear (customer|user|client|member|account holder)|valued customer)\b",
     "Impersonal greetings suggest a bulk message.", "low"),
]
BRANDS = ["paypal", "microsoft", "apple", "amazon", "google", "netflix", "facebook", "instagram", "sbi", "hdfc", "icici", "paytm", "dhl", "fedex", "irs", "whatsapp"]


def email_indicators(text: str) -> list:
    out = []
    for name, rx, why, sev in EMAIL_RULES:
        found = [m.group(0) for m in re.finditer(rx, text, re.I)]
        if found:
            out.append({"name": name, "why": why, "severity": sev, "matches": sorted(set(f.lower() for f in found))[:5]})
    urls = _URL_RE.findall(text)
    if urls:
        bad = [u for u in urls if url_indicators(u)]
        if bad:
            out.append({"name": "Suspicious link structure", "why": "A link in the message has risky structure.",
                        "severity": "medium", "matches": [u[:60] for u in bad[:3]]})
    hits = [b for b in BRANDS if re.search(rf"\b{b}\b", text, re.I)]
    if hits and any(i["severity"] == "high" for i in out):
        out.append({"name": "Possible brand impersonation", "why": "A well-known brand is mentioned alongside risky requests.",
                    "severity": "medium", "matches": hits[:3]})
    return out


def top_terms(pipe, text: str, k: int = 6) -> list:
    try:
        vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
        coef = _coef(clf)
        if coef is None:
            return []
        classes = list(clf.classes_)
        sign = 1.0 if classes.index("phishing") == 1 else -1.0
        row = vec.transform([text]).tocoo()
        names = vec.get_feature_names_out()
        scored = [(names[c], float(v) * float(coef[0][c]) * sign) for c, v in zip(row.col, row.data)]
        scored = [s for s in scored if s[1] > 0]
        return [{"term": t, "weight": round(w, 3)} for t, w in sorted(scored, key=lambda s: -s[1])[:k]]
    except Exception:
        return []


def validate_text(text: str) -> str:
    t = (text or "").strip()
    if len(t) < 10:
        raise ValueError("Enter at least 10 characters of message text.")
    if len(t) > config.MAX_EMAIL_CHARS:
        raise ValueError(f"Message is too long (max {config.MAX_EMAIL_CHARS:,} characters).")
    return t


def predict_email(text: str) -> dict:
    t = validate_text(text)
    art = load_artifact("email")
    pipe = art["pipeline"]
    proba = pipe.predict_proba([t])[0]
    classes = list(pipe.classes_)
    p = float(proba[classes.index("phishing")])
    label = "Phishing" if p >= 0.65 else "Suspicious" if p >= 0.35 else "Legitimate"
    inds = email_indicators(t)
    return {"engine": "email", "engine_name": config.ENGINES["email"]["title"], "model": art["meta"]["selected"],
            "label": label, "confidence": float(max(proba)), "risk_score": round(p * 100, 1),
            "risk_level": risk_level(p * 100), "indicators": inds, "terms": top_terms(pipe, t),
            "phrases": [m for i in inds for m in i["matches"]], "characteristics": {}}

# --------------------------------------------------------------------------- #
# URL inspection (static only - never visits the URL)
# --------------------------------------------------------------------------- #
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "rebrand.ly", "cutt.ly", "shorturl.at", "rb.gy"}
RISKY_TLDS = {"zip", "mov", "xyz", "top", "tk", "ml", "ga", "cf", "gq", "click", "country", "work"}
_IP_RE = re.compile(r"^(\d{1,3}\.){3}\d{1,3}$")


def parse_url(url: str):
    u = (url or "").strip()
    if not u or len(u) > config.MAX_URL_CHARS or re.search(r"\s", u):
        raise ValueError("Enter a single URL without spaces (max 2048 characters).")
    p = urlparse(u if "://" in u else "http://" + u)
    if p.scheme not in ("http", "https") or not p.hostname or "." not in p.hostname:
        raise ValueError("That does not look like a valid http(s) URL.")
    return u, p


def url_characteristics(url: str) -> dict:
    u, p = parse_url(url)
    host = p.hostname or ""
    labels = host.split(".")
    return {"url_length": len(u), "host": host, "host_length": len(host), "https": p.scheme == "https" and "://" in u,
            "dots": u.count("."), "subdomains": max(len(labels) - 2, 0), "digits": sum(c.isdigit() for c in u),
            "hyphens_in_host": host.count("-"), "special_chars": sum(not c.isalnum() for c in u),
            "path_length": len(p.path), "query_params": len([q for q in p.query.split("&") if q]),
            "is_ip_host": bool(_IP_RE.match(host)), "has_at": "@" in u, "tld": labels[-1].lower()}


def url_indicators(url: str) -> list:
    try:
        c = url_characteristics(url)
    except ValueError:
        return []
    out = []

    def add(n, why, sev="medium"):
        out.append({"name": n, "why": why, "severity": sev, "matches": []})
    if c["is_ip_host"]:
        add("IP address as hostname", "Legitimate sites almost always use a domain name.", "high")
    if c["host"] in SHORTENERS:
        add("URL shortener", "The real destination is hidden behind the short link.")
    if c["has_at"]:
        add("'@' in URL", "Text before '@' can disguise the real host.", "high")
    if not c["https"]:
        add("No HTTPS in URL", "Traffic is not encrypted. HTTPS alone does not make a site safe.", "low")
    if c["subdomains"] >= 3:
        add("Many subdomains", "Deep subdomain chains are used to imitate trusted names.")
    if c["hyphens_in_host"] >= 2:
        add("Hyphen-heavy hostname", "Look-alike domains often chain hyphens.", "low")
    if c["tld"] in RISKY_TLDS:
        add("Frequently abused TLD", f".{c['tld']} is often used in throwaway domains. Not proof of abuse.", "low")
    if c["url_length"] > 100:
        add("Very long URL", "Long URLs can hide the real destination.", "low")
    h = c["host"]
    for b in BRANDS:
        if b in h and not re.search(rf"(^|\.){b}\.(com|in|co\.in|net|org)$", h):
            add("Brand name in unrelated domain", f"'{b}' appears in the hostname but the registered domain looks different.", "medium")
            break
    return out


# --------------------------------------------------------------------------- #
# ENGINE 2 - URL features (numeric schema reconstructed from the URL)
# --------------------------------------------------------------------------- #
def _u(url):
    u, p = parse_url(url)
    return u, p, p.hostname or ""


EXTRACTORS = {
    "url_length": (lambda u, p, h: len(u), ["urllength", "lengthurl", "lenurl", "urllen"]),
    "host_length": (lambda u, p, h: len(h), ["domainlength", "hostnamelength", "lengthhostname", "hostlength"]),
    "is_ip": (lambda u, p, h: int(bool(_IP_RE.match(h))), ["isdomainip", "ipaddress", "havingip", "usingip", "hasip"]),
    "subdomains": (lambda u, p, h: max(len(h.split(".")) - 2, 0), ["noofsubdomain", "numsubdomains", "subdomains", "subdomaincount"]),
    "letters": (lambda u, p, h: sum(c.isalpha() for c in u), ["nooflettersinurl", "numletters", "letterscount"]),
    "digits": (lambda u, p, h: sum(c.isdigit() for c in u), ["noofdegitsinurl", "noofdigitsinurl", "numdigits", "digitscount"]),
    "equals": (lambda u, p, h: u.count("="), ["noofequalsinurl", "numequals", "equalscount"]),
    "qmarks": (lambda u, p, h: u.count("?"), ["noofqmarkinurl", "numquestionmarks", "qmarkcount"]),
    "ampersands": (lambda u, p, h: u.count("&"), ["noofampersandinurl", "numampersands", "ampersandcount"]),
    "other_special": (lambda u, p, h: sum((not c.isalnum()) and c not in "=?&" for c in u), ["noofotherspecialcharsinurl", "numspecialchars", "specialcharscount"]),
    "https": (lambda u, p, h: int(p.scheme == "https" and u.lower().startswith("https")), ["ishttps", "https", "httpstoken"]),
    "dots": (lambda u, p, h: u.count("."), ["numdots", "nbdots", "dotscount", "qtydoturl"]),
    "hyphens": (lambda u, p, h: u.count("-"), ["numdash", "nbhyphens", "hyphenscount", "qtyhyphenurl"]),
    "at_symbol": (lambda u, p, h: int("@" in u), ["ataymbol", "atsymbol", "havingatsymbol", "hasat"]),
    "tld_length": (lambda u, p, h: len(h.split(".")[-1]), ["tldlength"]),
    "path_length": (lambda u, p, h: len(p.path), ["pathlength", "lengthpath"]),
}
ALIAS = {a: k for k, (_, al) in EXTRACTORS.items() for a in al}


def norm_name(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def extract_vector(url: str, feature_names: list) -> list:
    u, p, h = _u(url)
    return [float(EXTRACTORS[ALIAS[norm_name(n)]][0](u, p, h)) for n in feature_names]


def load_url_features_dataset():
    files = discover("url_features")
    if not files:
        raise DatasetError("No URL-features CSV in dataset/.")
    cols, rows = read_csv(files[0])
    target = find_col(cols, ["label", "class", "target", "status", "result", "is_phishing", "phishing", "type"])
    rep = {"files": [{"file": files[0].name, "columns": cols, "rows": len(rows), "label_col": target}], "notes": []}
    if not target:
        raise DatasetError(f"Could not identify the target column in {cols}.")
    usable, unsupported, nonnumeric = [], [], []
    for c in cols:
        if c == target:
            continue
        if norm_name(c) in ALIAS:
            usable.append(c)
        else:
            unsupported.append(c)
    for c in list(usable):
        try:
            for r in rows[:2000]:
                v = (r.get(c) or "").strip()
                if v:
                    float(v)
        except ValueError:
            usable.remove(c)
            nonnumeric.append(c)
    rep["features_used"], rep["features_excluded_unsupported"], rep["features_nonnumeric"] = usable, unsupported, nonnumeric
    if len(usable) < 5:
        raise DatasetError(f"Fewer than 5 dataset columns matched: {usable}")
    X, y, seen, missing, raw = [], [], set(), 0, 0
    pos_strs, neg_strs = {"phishing", "malicious", "bad", "1"}, {"legitimate", "benign", "good", "safe", "0", "legit"}
    for r in rows:
        raw += 1
        l = (r.get(target) or "").strip().lower()
        try:
            if l not in pos_strs | neg_strs:
                l = str(int(float(l)))
        except ValueError:
            continue
        lab = "phishing" if l in pos_strs else "legitimate" if l in neg_strs else None
        if lab is None:
            continue
        vec = []
        for c in usable:
            v = (r.get(c) or "").strip()
            if v == "":
                missing += 1
            vec.append(float(v) if v else float("nan"))
        k = (tuple(vec), lab)
        if k in seen:
            continue
        seen.add(k)
        X.append(vec)
        y.append(lab)
    rep.update(raw_rows=raw, missing_cells=missing, duplicates_removed=raw - len(X), final_rows=len(X),
               class_distribution={c: y.count(c) for c in sorted(set(y))})
    return X, y, rep, usable


def train_url_features() -> dict:
    X, y, rep, usable = load_url_features_dataset()
    X, y = _cap(X, y, rep["notes"])
    pre = lambda: [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]
    cands = {
        "Logistic Regression": Pipeline(pre() + [("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))]),
        "Random Forest": Pipeline(pre() + [("clf", RandomForestClassifier(n_estimators=200, n_jobs=-1, class_weight="balanced", random_state=config.RANDOM_STATE))]),
        "Gradient Boosting": Pipeline(pre() + [("clf", GradientBoostingClassifier(random_state=config.RANDOM_STATE))]),
    }
    limits = ["Uses only URL-derivable columns; static analysis only."]
    return compare_and_save("url_features", cands, X, y,
                            {"dataset": rep, "feature_names": usable, "features": f"{len(usable)} numeric URL features", "limitations": limits}, "phishing")


def predict_url_features(url: str) -> dict:
    art = load_artifact("url_features")
    meta, pipe = art["meta"], art["pipeline"]
    vec = extract_vector(url, meta["feature_names"])
    proba = pipe.predict_proba([vec])[0]
    classes = list(pipe.classes_)
    p = float(proba[classes.index("phishing")])
    return {"engine": "url_features", "engine_name": config.ENGINES["url_features"]["title"], "model": meta["selected"],
            "label": "Phishing" if p >= 0.5 else "Legitimate", "confidence": float(max(proba)),
            "risk_score": round(p * 100, 1), "risk_level": risk_level(p * 100), "indicators": url_indicators(url), "terms": [],
            "phrases": [], "characteristics": url_characteristics(url)}


# --------------------------------------------------------------------------- #
# ENGINE 3 - raw malicious URL (char n-grams + structure, multiclass)
# --------------------------------------------------------------------------- #
def _hand(u: str) -> list:
    try:
        p = urlparse(u if "://" in u else "http://" + u)
        h = p.hostname or ""
        path_len = len(p.path)
        q_len = len([q for q in p.query.split("&") if q])
    except ValueError:
        h = ""
        path_len = 0
        q_len = 0
    return [len(u), len(h), u.count("."), max(len(h.split(".")) - 2, 0), sum(not c.isalnum() for c in u),
            sum(c.isdigit() for c in u), int(bool(_IP_RE.match(h))), path_len,
            q_len, int("@" in u), h.count("-")]


def url_hand_features(urls):
    return [_hand(u) for u in urls]


def _url_features_union() -> FeatureUnion:
    return FeatureUnion([
        ("chars", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=5, max_features=200000, sublinear_tf=True)),
        ("hand", Pipeline([("f", FunctionTransformer(url_hand_features)), ("s", MaxAbsScaler())])),
    ])


URL_LABELS = {"benign": "benign", "legitimate": "benign", "phishing": "phishing", "defacement": "defacement", "malware": "malware"}


def load_malicious_dataset():
    files = discover("malicious_url")
    if not files:
        raise DatasetError("No malicious-URL CSV in dataset/. Name it so it contains 'malicious' (e.g. malicious_urls.csv).")
    cols, rows = read_csv(files[0])
    ucol, tcol = find_col(cols, ["url", "urls", "link"]), find_col(cols, ["type", "label", "class", "category"])
    rep = {"files": [{"file": files[0].name, "columns": cols, "rows": len(rows), "text_col": ucol, "label_col": tcol}], "notes": []}
    if not ucol or not tcol:
        raise DatasetError(f"Expected 'url' and 'type' columns; found {cols}.")
    seen, X, y, raw, bad, unk = {}, [], [], 0, 0, set()
    for r in rows:
        raw += 1
        u, l = (r.get(ucol) or "").strip(), (r.get(tcol) or "").strip().lower()
        if not u or not l:
            bad += 1
            continue
        if l not in URL_LABELS:
            unk.add(l)
            bad += 1
            continue
        if u in seen:
            continue
        seen[u] = URL_LABELS[l]
    for u, l in seen.items():
        X.append(u)
        y.append(l)
    rep.update(raw_rows=raw, invalid_or_unmapped_dropped=bad, duplicates_removed=raw - bad - len(X), final_rows=len(X),
               class_distribution={c: y.count(c) for c in sorted(set(y))}, unknown_labels=sorted(unk))
    if rep["class_distribution"]:
        top, low = max(rep["class_distribution"].values()), min(rep["class_distribution"].values())
        rep["notes"].append(f"Class imbalance ratio {top / max(low, 1):.1f}:1; class_weight='balanced' used where supported.")
    rep["notes"].append("Duplicate URLs keep their first label. Scheme-less URLs are used as given.")
    return X, y, rep


def train_malicious_url() -> dict:
    X, y, rep = load_malicious_dataset()
    X, y = _cap(X, y, rep["notes"])
    cands = {
        "Multinomial Naive Bayes": Pipeline([("f", _url_features_union()), ("clf", MultinomialNB())]),
        "Logistic Regression": Pipeline([("f", _url_features_union()), ("clf", LogisticRegression(solver="saga", max_iter=500, class_weight="balanced"))]),
        "Linear SVM (calibrated)": Pipeline([("f", _url_features_union()), ("clf", CalibratedClassifierCV(LinearSVC(class_weight="balanced", dual="auto"), cv=3))]),
    }
    limits = ["Learned from a historical snapshot; a 'benign' prediction does not mean a URL is safe today.",
              "Predictions are from URL text only; the URL is never opened and no reputation lookup is made."]
    return compare_and_save("malicious_url", cands, X, y,
                            {"dataset": rep, "features": "Character 3-5-gram TF-IDF + 11 structural features", "limitations": limits}, "phishing")


def predict_malicious_url(url: str) -> dict:
    u, _ = parse_url(url)
    art = load_artifact("malicious_url")
    pipe = art["pipeline"]
    proba = pipe.predict_proba([u])[0]
    classes = list(pipe.classes_)
    best = max(range(len(classes)), key=lambda i: proba[i])
    risk = (1 - float(proba[classes.index("benign")])) * 100 if "benign" in classes else 0.0
    return {"engine": "malicious_url", "engine_name": config.ENGINES["malicious_url"]["title"], "model": art["meta"]["selected"],
            "label": classes[best].title(), "confidence": float(proba[best]), "risk_score": round(risk, 1),
            "risk_level": risk_level(risk), "indicators": url_indicators(u), "terms": [], "phrases": [],
            "class_probabilities": {c.title(): round(float(p), 4) for c, p in zip(classes, proba)},
            "characteristics": url_characteristics(u)}


TRAINERS = {"email": train_email, "url_features": train_url_features, "malicious_url": train_malicious_url}
PREDICTORS = {"email": predict_email, "url_features": predict_url_features, "malicious_url": predict_malicious_url}


def train(engine: str) -> dict:
    meta = TRAINERS[engine]()
    load_artifact(engine, refresh=True)
    return meta


# --------------------------------------------------------------------------- #
# Explanations (Gemini is explanation-only; ML result is passed in, never produced by it)
# --------------------------------------------------------------------------- #
ACTIONS = {
    "Phishing": "Do not click links, open attachments or reply. Report it and delete it. If you already entered a password, change it and enable 2-step verification.",
    "Suspicious": "Treat with caution. Verify through the official website or app (typed in manually), not through this message.",
    "Legitimate": "No strong threat signals found, but stay careful with unexpected requests for money or credentials.",
}


def recommended_action(res: dict) -> str:
    lab = res["label"]
    if lab in ACTIONS:
        return ACTIONS[lab]
    if lab in ("Benign",):
        return "The model sees no known malicious pattern. This is based on an old dataset, not a live check. Stay cautious."
    return "Do not open this URL. Treat it as unsafe and report it if it arrived in a message."


def fallback_explanation(res: dict) -> str:
    inds = ", ".join(i["name"] for i in res["indicators"]) or "none detected"
    return (f"The {res['engine_name']} model ({res['model']}) classified this as {res['label']} with "
            f"{res['confidence']*100:.0f}% model confidence (risk score {res['risk_score']}/100). "
            f"Rule-based indicators: {inds}. Model confidence is not a guarantee of malicious or safe intent.")


def gemini_explain(res: dict):
    """Returns (text or None, error or None). Never raises."""
    if not config.GEMINI_API_KEY:
        return None, "Gemini API key not configured."
    try:
        from google import genai
        payload = {k: res.get(k) for k in ("engine_name", "model", "label", "confidence", "risk_score", "risk_level")}
        payload["indicators"] = [{"name": i["name"], "why": i["why"]} for i in res["indicators"]]
        payload["influential_terms"] = [t["term"] for t in res.get("terms", [])]
        prompt = ("You explain phishing-detection results to non-experts. The classification below was produced by a "
                  "machine-learning model; do NOT change it or invent new findings. Reply in under 150 words with exactly "
                  "these headings: Threat Summary, Why It Was Flagged, Important Indicators, Recommended Actions. "
                  "Be honest that the result is probabilistic.\n\n" + json.dumps(payload))
        out = genai.Client(api_key=config.GEMINI_API_KEY).models.generate_content(model=config.GEMINI_MODEL, contents=prompt)
        return (out.text or "").strip() or None, None
    except Exception as exc:
        return None, f"Gemini unavailable ({type(exc).__name__})."
