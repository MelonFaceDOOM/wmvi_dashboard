from __future__ import annotations

import base64
import datetime as dt
import hashlib
import hmac
import json
import os
import urllib.parse
import urllib.request
from io import StringIO
from typing import Any

import pandas as pd
import streamlit as st


# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------

APP_TITLE = "WMVI Pipeline Dashboard"
AZURE_API_VERSION = "2023-11-03"


# ----------------------------------------------------------------------
# Blob download helpers (Shared Key, no Azure SDK)
# ----------------------------------------------------------------------

def _build_blob_auth_header(
    *,
    account: str,
    account_key: str,
    method: str,
    url: str,
    headers: dict[str, str],
) -> str:
    canonicalized_headers = {
        k.lower(): " ".join(v.strip().split())
        for k, v in headers.items()
        if k.lower().startswith("x-ms-")
    }
    canonicalized_headers_s = "".join(
        f"{k}:{canonicalized_headers[k]}\n" for k in sorted(canonicalized_headers)
    )

    parsed = urllib.parse.urlparse(url)
    canonicalized_resource = f"/{account}{parsed.path}"

    if parsed.query:
        params = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
        for key in sorted(k.lower() for k in params):
            vals = params[key]
            canonicalized_resource += f"\n{key}:{','.join(sorted(vals))}"

    string_to_sign = (
        f"{method}\n"
        f"\n"   # Content-Encoding
        f"\n"   # Content-Language
        f"\n"   # Content-Length
        f"\n"   # Content-MD5
        f"\n"   # Content-Type
        f"\n"   # Date
        f"\n"   # If-Modified-Since
        f"\n"   # If-Match
        f"\n"   # If-None-Match
        f"\n"   # If-Unmodified-Since
        f"\n"   # Range
        f"{canonicalized_headers_s}"
        f"{canonicalized_resource}"
    )

    key_bytes = base64.b64decode(account_key)
    sig = base64.b64encode(
        hmac.new(key_bytes, string_to_sign.encode("utf-8"), hashlib.sha256).digest()
    ).decode("utf-8")

    return f"SharedKey {account}:{sig}"


def _download_blob_text(
    *,
    account: str,
    account_key: str,
    container: str,
    blob_name: str,
) -> str:
    url = f"https://{account}.blob.core.windows.net/{container}/{blob_name.lstrip('/')}"

    x_ms_date = dt.datetime.now(dt.timezone.utc).strftime("%a, %d %b %Y %H:%M:%S GMT")
    headers = {
        "x-ms-date": x_ms_date,
        "x-ms-version": AZURE_API_VERSION,
    }
    auth = _build_blob_auth_header(
        account=account,
        account_key=account_key,
        method="GET",
        url=url,
        headers=headers,
    )

    req = urllib.request.Request(url, method="GET")
    req.add_header("x-ms-date", x_ms_date)
    req.add_header("x-ms-version", AZURE_API_VERSION)
    req.add_header("Authorization", auth)

    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read().decode("utf-8")


# ----------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------

@st.cache_data(ttl=60, show_spinner=False)
def load_dashboard_data() -> dict[str, Any]:
    source_kind = os.environ.get("DASHBOARD_SOURCE_KIND", "local").strip().lower()

    if source_kind == "local":
        path = os.environ.get("DASHBOARD_JSON_PATH", "dashboard_summary.json")
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    if source_kind == "azure":
        account = os.environ["AZURE_STORAGE_ACCOUNT"]
        account_key = os.environ["AZURE_STORAGE_KEY"]
        container = os.environ["AZURE_STORAGE_CONTAINER"]
        prefix = os.environ.get("AZURE_STORAGE_PREFIX", "").strip("/")
        blob_name = os.environ.get("DASHBOARD_BLOB_NAME", "dashboard_summary.json").strip("/")

        blob_name = os.environ.get("DASHBOARD_BLOB_NAME", "dashboard_summary.json").strip("/")
        text = _download_blob_text(
            account=account,
            account_key=account_key,
            container=container,
            blob_name=blob_name,
        )
        return json.loads(text)

    raise RuntimeError(f"Unsupported DASHBOARD_SOURCE_KIND: {source_kind!r}")


# ----------------------------------------------------------------------
# Display helpers
# ----------------------------------------------------------------------

def _df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def _show_df(rows: list[dict[str, Any]]) -> None:
    df = _df(rows)
    if df.empty:
        st.caption("(no rows)")
    else:
        st.dataframe(df, width="stretch")


def _metric_str(v: Any) -> str:
    if v is None or v == "":
        return "—"
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, float):
        return f"{v:,.2f}"
    return str(v)


def _show_ingestion_daily(rows: list[dict[str, Any]]) -> None:
    st.subheader("Ingestion by platform (last 30 days)")

    df = _df(rows)
    if df.empty:
        st.caption("(no rows)")
        return

    df["day"] = pd.to_datetime(df["day"]).dt.date
    pivot = (
        df.pivot_table(index="day", columns="platform", values="n", aggfunc="sum", fill_value=0)
        .sort_index()
    )

    st.line_chart(pivot)
    st.dataframe(df.sort_values(["day", "platform"]), width="stretch")


def _show_is_en_counts(rows: list[dict[str, Any]]) -> None:
    st.subheader("is_en counts by day/platform (last 7 days)")

    df = _df(rows)
    if df.empty:
        st.caption("(no rows)")
        return

    df["day"] = pd.to_datetime(df["day"]).dt.date
    st.dataframe(df.sort_values(["day", "platform"]), width="stretch")

    totals = df.copy()
    totals["labeled_total"] = totals["is_en_true"].fillna(0) + totals["is_en_false"].fillna(0)
    totals["all_total"] = (
        totals["is_en_true"].fillna(0)
        + totals["is_en_false"].fillna(0)
        + totals["is_en_null"].fillna(0)
    )

    st.markdown("**Daily totals across all platforms**")
    by_day = (
        totals.groupby("day", as_index=True)[["is_en_true", "is_en_false", "is_en_null"]]
        .sum()
        .sort_index()
    )
    st.line_chart(by_day)


def _show_term_matches(rows: list[dict[str, Any]]) -> None:
    st.subheader("Term matching per day (last 30 days)")

    df = _df(rows)
    if df.empty:
        st.caption("(no rows)")
        return

    df["day"] = pd.to_datetime(df["day"]).dt.date
    plot_df = df.set_index("day")[["matches"]].sort_index()

    st.line_chart(plot_df)
    st.dataframe(df.sort_values("day"), width="stretch")


def _show_transcription_section(
    *,
    title: str,
    daily_rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
) -> None:
    st.subheader(title)

    summary_df = _df(summary_rows)
    if summary_df.empty:
        st.caption("(no summary rows)")
    else:
        row = summary_df.iloc[0].to_dict()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total", _metric_str(row.get("total")))
        c2.metric("Completed", _metric_str(row.get("completed")))
        c3.metric("In progress", _metric_str(row.get("in_progress")))
        c4.metric("Percent completion", _metric_str(row.get("percent_completion")))

        c5, c6 = st.columns(2)
        c5.metric("Avg completed/day (30d)", _metric_str(row.get("avg_completed_per_day_30d")))
        c6.metric("Estimated finish date", _metric_str(row.get("estimated_finish_date")))

        with st.expander("Summary details"):
            st.dataframe(summary_df, width="stretch")

    st.markdown("**Completions per day (last 30 days)**")
    daily_df = _df(daily_rows)
    if daily_df.empty:
        st.caption("(no rows)")
    else:
        daily_df["day"] = pd.to_datetime(daily_df["day"]).dt.date
        plot_df = daily_df.set_index("day")[["transcriptions"]].sort_index()
        st.line_chart(plot_df)
        st.dataframe(daily_df.sort_values("day"), width="stretch")


# ----------------------------------------------------------------------
# App
# ----------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    st.title(APP_TITLE)

    try:
        data = load_dashboard_data()
    except Exception as e:
        st.error(f"Failed to load dashboard data: {type(e).__name__}: {e}")
        st.stop()

    generated_at = data.get("generated_at_utc", "")
    st.caption(f"Generated at: {generated_at}")

    with st.sidebar:
        st.header("Source")
        st.write(f"Mode: `{os.environ.get('DASHBOARD_SOURCE_KIND', 'local')}`")
        if os.environ.get("DASHBOARD_SOURCE_KIND", "local").strip().lower() == "local":
            st.write(f"Path: `{os.environ.get('DASHBOARD_JSON_PATH', 'dashboard_summary.json')}`")
        else:
            st.write(f"Container: `{os.environ.get('AZURE_STORAGE_CONTAINER', '')}`")
            st.write(f"Prefix: `{os.environ.get('AZURE_STORAGE_PREFIX', '')}`")
            st.write(f"Blob: `{os.environ.get('DASHBOARD_BLOB_NAME', 'dashboard_summary.json')}`")

    _show_ingestion_daily(data.get("ingestion_daily", []))
    st.divider()

    _show_is_en_counts(data.get("is_en_counts_7d", []))
    st.divider()

    _show_term_matches(data.get("term_matches_per_day", []))
    st.divider()

    _show_transcription_section(
        title="Podcast transcriptions",
        daily_rows=data.get("podcast_transcriptions_per_day", []),
        summary_rows=data.get("podcast_transcription_summary", []),
    )
    st.divider()

    _show_transcription_section(
        title="YouTube transcriptions",
        daily_rows=data.get("youtube_transcriptions_per_day", []),
        summary_rows=data.get("youtube_transcription_summary", []),
    )


if __name__ == "__main__":
    main()