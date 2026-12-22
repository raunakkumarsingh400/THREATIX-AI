"""THREATIX AI persistent scan history (MongoDB Atlas)."""
import json
import os
import re
from datetime import datetime, timezone

import streamlit as st
from pymongo import ASCENDING, DESCENDING, MongoClient

import config

MONGO_URI = getattr(config, "MONGO_URI", "") or os.getenv("MONGO_URI", "").strip()
MONGO_DB_NAME = getattr(config, "MONGO_DB_NAME", "") or os.getenv("MONGO_DB_NAME", "THREATIX-AI").strip()


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


@st.cache_resource
def _get_client() -> MongoClient:
    if not MONGO_URI:
        raise ValueError("MONGO_URI is not set in .env")
    return MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)


def _db():
    return _get_client()[MONGO_DB_NAME]


def init_db():
    db = _db()
    db.scans.create_index([("ts", DESCENDING)])
    db.settings.create_index([("k", ASCENDING)], unique=True)


def get_setting(k: str, default: str = "0") -> str:
    r = _db().settings.find_one({"k": k})
    return r["v"] if r else default


def set_setting(k: str, v: str):
    _db().settings.update_one({"k": k}, {"$set": {"k": k, "v": v}}, upsert=True)


def add_scan(res: dict, input_type: str, explanation: str, preview: str = ""):
    keep = get_setting("store_preview") == "1"
    doc = {
        "ts": now_iso(),
        "input_type": input_type,
        "engine": res["engine_name"],
        "prediction": res["label"],
        "risk_level": res["risk_level"],
        "risk_score": float(res["risk_score"]),
        "confidence": float(res["confidence"]),
        "indicators": json.dumps([i["name"] for i in res["indicators"]]),
        "explanation": explanation,
        "preview": preview[:80] if keep else "",
    }
    _db().scans.insert_one(doc)


def query_scans(search: str = "", prediction: str = "All", sort: str = "Newest") -> list:
    query = {}
    if prediction != "All":
        query["prediction"] = prediction
    if search:
        pattern = {"$regex": re.escape(search), "$options": "i"}
        query["$or"] = [
            {"indicators": pattern},
            {"engine": pattern},
            {"prediction": pattern},
            {"preview": pattern},
        ]

    order_map = {
        "Newest": ("_id", DESCENDING),
        "Oldest": ("_id", ASCENDING),
        "Highest risk": ("risk_score", DESCENDING),
        "Lowest risk": ("risk_score", ASCENDING),
    }
    field, direction = order_map[sort]

    rows = []
    for r in _db().scans.find(query).sort(field, direction):
        r["id"] = str(r.pop("_id"))
        rows.append(r)
    return rows


def clear_scans():
    _db().scans.delete_many({})