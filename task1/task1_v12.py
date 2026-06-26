import os
import subprocess
import sys
from collections import defaultdict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WHEELHOUSE = os.path.join(SCRIPT_DIR, "wheelhouse")
RUNTIME_PACKAGES = "/tmp/packages_lgbm"


def ensure_lightgbm():
    try:
        import lightgbm as _lightgbm
        return _lightgbm
    except Exception:
        pass

    if os.path.isdir(RUNTIME_PACKAGES) and RUNTIME_PACKAGES not in sys.path:
        sys.path.insert(0, RUNTIME_PACKAGES)
    try:
        import lightgbm as _lightgbm
        return _lightgbm
    except Exception:
        pass

    if not os.path.isdir(WHEELHOUSE):
        raise RuntimeError(f"Missing wheelhouse directory: {WHEELHOUSE}")

    os.makedirs(RUNTIME_PACKAGES, exist_ok=True)
    subprocess.check_call([
        sys.executable,
        "-m",
        "pip",
        "install",
        "--no-index",
        "--find-links",
        WHEELHOUSE,
        "--upgrade",
        "--force-reinstall",
        "-t",
        RUNTIME_PACKAGES,
        "lightgbm",
    ])
    if RUNTIME_PACKAGES not in sys.path:
        sys.path.insert(0, RUNTIME_PACKAGES)
    import lightgbm as _lightgbm
    return _lightgbm


import numpy as np
import pandas as pd

lgb = ensure_lightgbm()

TRAIN_PATH = "/work/data/task1/dataset_train.csv"
TEST_PATH = "/work/data/task1/dataset_test.csv"
OUT_PATH = "/work/task1/submit/prediction.csv"
MODEL_PATH = "/work/task1/submit/lgbm_light_model.txt"
TUNING_LOG_PATH = "/work/task1/submit/lgbm_tuning_log.txt"
DIAGNOSTIC_LOG_PATH = "/work/task1/submit/model_diagnostics.txt"
MODEL_A_PATH = "/work/task1/submit/lgbm_model_a.txt"
MODEL_B_PATH = "/work/task1/submit/lgbm_model_b.txt"

HISTORY_START = "2025-03-01"
PRED_DATE = "2025-04-01"
PRED_NEXT_DATE = "2025-04-02"

MAX_CAND_PER_USER = 80
NEG_PER_POS = 4
MAX_TRAIN_ROWS = 900_000
ENABLE_TUNING = True
TUNE_TRAIN_MAX_ROWS = 250_000
TUNE_VALID_MAX_ROWS = 120_000
TUNE_VALID_USER_MOD = 5
TUNE_VALID_USER_REM = 0
WINDOW_DAYS = [1, 3, 7]
NO_ACTIVITY_ITEM = "|||"
MODEL_A_WEIGHT = 0.58
MODEL_B_WEIGHT = 0.34
RULE_WEIGHT = 0.08
BLEND_TRAIN_MAX_ROWS = 250_000
BLEND_VALID_MAX_ROWS = 120_000


def detect_time_col(path):
    cols = pd.read_csv(path, nrows=0).columns.tolist()
    if "acs_tm" in cols:
        return "acs_tm"
    if "act_tm" in cols:
        return "act_tm"
    raise KeyError("Cannot find time column: expected acs_tm or act_tm")


def load_user_ids(path):
    return pd.read_csv(path, usecols=["user_id"])["user_id"].fillna("").astype(str).unique()


def print_month_counts(name, df):
    counts = df["acs_tm"].dt.to_period("M").value_counts().sort_index()
    print(f"{name} month counts:", flush=True)
    print(counts, flush=True)


def load_data(path, start=None, end=None):
    time_col = detect_time_col(path)
    usecols = ["user_id", "action_typ", "prod_typ", "prod_sub_typ", "rsk_lvl", time_col]
    df = pd.read_csv(path, usecols=usecols)
    if time_col != "acs_tm":
        df = df.rename(columns={time_col: "acs_tm"})

    df["acs_tm"] = pd.to_datetime(df["acs_tm"])
    if start is not None:
        df = df[df["acs_tm"] >= start]
    if end is not None:
        df = df[df["acs_tm"] < end]
    df = df.copy()

    for col in ["user_id", "action_typ", "prod_typ", "prod_sub_typ", "rsk_lvl"]:
        df[col] = df[col].fillna("").astype(str)

    df["date"] = df["acs_tm"].dt.date
    df["hour"] = df["acs_tm"].dt.hour.astype("int16")
    df["weekday"] = df["acs_tm"].dt.weekday.astype("int16")
    df["is_weekend"] = df["weekday"].isin([5, 6]).astype("int8")
    df["item_id"] = (
        df["action_typ"] + "|" +
        df["prod_typ"] + "|" +
        df["prod_sub_typ"] + "|" +
        df["rsk_lvl"]
    )
    return df


def top_items_by_group(df, group_col, topn):
    tmp = (
        df.groupby([group_col, "item_id"])
        .size()
        .reset_index(name="cnt")
        .sort_values([group_col, "cnt"], ascending=[True, False])
    )
    return tmp.groupby(group_col)["item_id"].apply(lambda x: list(x.head(topn))).to_dict()


def user_top_items(df, topn):
    tmp = (
        df.groupby(["user_id", "item_id"])
        .size()
        .reset_index(name="cnt")
        .sort_values(["user_id", "cnt"], ascending=[True, False])
    )
    return tmp.groupby("user_id")["item_id"].apply(lambda x: list(x.head(topn))).to_dict()


def build_candidates(hist_df, all_users, label_df=None):
    print("building candidates", flush=True)
    global_hot = hist_df["item_id"].value_counts().head(80).index.tolist()
    user_all_hot = user_top_items(hist_df, topn=15)

    max_time = hist_df["acs_tm"].max()
    recent_7d = hist_df[hist_df["acs_tm"] >= max_time - pd.Timedelta(days=7)]
    user_recent_hot = user_top_items(recent_7d, topn=18)

    recent_1d = hist_df[hist_df["acs_tm"] >= max_time - pd.Timedelta(days=1)]
    user_recent_order = (
        recent_1d.sort_values("acs_tm", ascending=False)
        .groupby("user_id")["item_id"]
        .apply(lambda x: list(dict.fromkeys(x.tolist()))[:15])
        .to_dict()
    )

    last = (
        hist_df.sort_values("acs_tm")
        .groupby("user_id")
        .tail(1)[["user_id", "rsk_lvl", "prod_typ", "prod_sub_typ"]]
    )
    last_info = last.set_index("user_id").to_dict("index")
    rsk_hot = top_items_by_group(hist_df, "rsk_lvl", topn=25)
    prod_hot = top_items_by_group(hist_df, "prod_typ", topn=25)
    sub_hot = top_items_by_group(hist_df, "prod_sub_typ", topn=25)

    true_items = {}
    if label_df is not None:
        true_items = (
            label_df[["user_id", "item_id"]]
            .drop_duplicates()
            .groupby("user_id")["item_id"]
            .apply(list)
            .to_dict()
        )

    rows = []
    for uid in all_users:
        true_for_user = true_items.get(uid, [])
        cand = []
        cand.extend(user_recent_order.get(uid, []))
        cand.extend(user_recent_hot.get(uid, []))
        cand.extend(user_all_hot.get(uid, []))

        info = last_info.get(uid)
        if info:
            cand.extend(rsk_hot.get(info["rsk_lvl"], []))
            cand.extend(prod_hot.get(info["prod_typ"], []))
            cand.extend(sub_hot.get(info["prod_sub_typ"], []))

        cand.extend(global_hot)
        cand.append(NO_ACTIVITY_ITEM)
        cand = list(dict.fromkeys(cand))
        if true_for_user:
            final_items = list(dict.fromkeys(true_for_user))
            for item in cand:
                if item not in final_items:
                    final_items.append(item)
                if len(final_items) >= MAX_CAND_PER_USER:
                    break
        else:
            final_items = cand[:MAX_CAND_PER_USER]
        for item in final_items:
            rows.append((uid, item))

    out = pd.DataFrame(rows, columns=["user_id", "item_id"]).drop_duplicates()
    print("candidate rows after cap:", out.shape, flush=True)
    return out


def build_features(hist_df, cand_df, pred_date):
    print("building features", flush=True)
    pred_date = pd.to_datetime(pred_date)
    data = cand_df.copy()
    rsk_map = {"R1": 1, "R2": 2, "R3": 3, "R4": 4, "R5": 5}

    user_cnt = hist_df.groupby("user_id").size().rename("user_total_cnt").reset_index()
    user_days = hist_df.groupby("user_id")["date"].nunique().rename("user_active_days").reset_index()
    user_hour = hist_df.groupby("user_id")["hour"].mean().rename("user_hour_mean").reset_index()
    user_weekend = hist_df.groupby("user_id")["is_weekend"].mean().rename("user_weekend_ratio").reset_index()

    last = hist_df.sort_values("acs_tm").groupby("user_id").tail(1)
    last = last[["user_id", "acs_tm", "action_typ", "prod_typ", "prod_sub_typ", "rsk_lvl", "item_id"]].rename(
        columns={
            "acs_tm": "last_tm",
            "action_typ": "last_action",
            "prod_typ": "last_prod",
            "prod_sub_typ": "last_sub",
            "rsk_lvl": "last_rsk",
            "item_id": "last_item",
        }
    )
    last["last_day_gap"] = (pred_date - last["last_tm"]).dt.days
    last["last_hour"] = last["last_tm"].dt.hour.astype("int16")
    last["last_weekday"] = last["last_tm"].dt.weekday.astype("int16")
    last["last_is_weekend"] = last["last_weekday"].isin([5, 6]).astype("int8")
    last = last.drop(columns=["last_tm"])

    for feat in [user_cnt, user_days, user_hour, user_weekend, last]:
        data = data.merge(feat, on="user_id", how="left")

    item_cnt = hist_df.groupby("item_id").size().rename("item_global_cnt").reset_index()
    data = data.merge(item_cnt, on="item_id", how="left")

    ui_cnt = hist_df.groupby(["user_id", "item_id"]).size().rename("user_item_cnt").reset_index()
    data = data.merge(ui_cnt, on=["user_id", "item_id"], how="left")

    for days in WINDOW_DAYS:
        start = pred_date - pd.Timedelta(days=days)
        tmp = hist_df[hist_df["acs_tm"] >= start]
        ucnt = tmp.groupby("user_id").size().rename(f"user_cnt_{days}d").reset_index()
        icnt = tmp.groupby("item_id").size().rename(f"item_cnt_{days}d").reset_index()
        uicnt = tmp.groupby(["user_id", "item_id"]).size().rename(f"user_item_cnt_{days}d").reset_index()
        data = data.merge(ucnt, on="user_id", how="left")
        data = data.merge(icnt, on="item_id", how="left")
        data = data.merge(uicnt, on=["user_id", "item_id"], how="left")

    # Calendar preference features. Prediction date 2025-04-01 is Tuesday.
    pred_weekday = pred_date.weekday()
    same_weekday = hist_df[hist_df["weekday"] == pred_weekday]
    workday = hist_df[hist_df["weekday"] < 5]
    this_week_start = pred_date - pd.Timedelta(days=7)
    this_week = hist_df[hist_df["acs_tm"] >= this_week_start]

    time_features = [
        (same_weekday.groupby("user_id").size().rename("user_same_weekday_cnt").reset_index(), ["user_id"]),
        (same_weekday.groupby("item_id").size().rename("item_same_weekday_cnt").reset_index(), ["item_id"]),
        (
            same_weekday.groupby(["user_id", "item_id"])
            .size()
            .rename("user_item_same_weekday_cnt")
            .reset_index(),
            ["user_id", "item_id"],
        ),
        (
            workday.groupby(["user_id", "item_id"])
            .size()
            .rename("user_item_workday_cnt")
            .reset_index(),
            ["user_id", "item_id"],
        ),
        (workday.groupby("item_id").size().rename("item_workday_cnt").reset_index(), ["item_id"]),
        (this_week.groupby("user_id").size().rename("user_this_week_cnt").reset_index(), ["user_id"]),
        (
            this_week.groupby(["user_id", "item_id"])
            .size()
            .rename("user_this_week_item_cnt")
            .reset_index(),
            ["user_id", "item_id"],
        ),
        (this_week.groupby("item_id").size().rename("item_this_week_cnt").reset_index(), ["item_id"]),
    ]
    for feat, keys in time_features:
        data = data.merge(feat, on=keys, how="left")

    data["user_same_weekday_ratio"] = (
        data["user_same_weekday_cnt"].fillna(0) / data["user_total_cnt"].replace(0, np.nan)
    ).fillna(0)
    data["item_same_weekday_ratio"] = (
        data["item_same_weekday_cnt"].fillna(0) / data["item_global_cnt"].replace(0, np.nan)
    ).fillna(0)
    data["item_this_week_ratio"] = (
        data["item_this_week_cnt"].fillna(0) / data["item_global_cnt"].replace(0, np.nan)
    ).fillna(0)

    # Time-of-day preference features.
    hist_time = hist_df[["user_id", "item_id", "hour", "weekday", "acs_tm"]].copy()
    hist_time["is_morning"] = hist_time["hour"].between(6, 11).astype("int8")
    hist_time["is_afternoon"] = hist_time["hour"].between(12, 17).astype("int8")
    hist_time["is_evening"] = hist_time["hour"].between(18, 23).astype("int8")
    hist_time["is_night"] = ((hist_time["hour"] <= 5)).astype("int8")
    user_time_ratio = hist_time.groupby("user_id").agg(
        user_morning_ratio=("is_morning", "mean"),
        user_afternoon_ratio=("is_afternoon", "mean"),
        user_evening_ratio=("is_evening", "mean"),
        user_night_ratio=("is_night", "mean"),
    ).reset_index()
    data = data.merge(user_time_ratio, on="user_id", how="left")

    last7_start = pred_date - pd.Timedelta(days=7)
    recent7_time = hist_time[hist_time["acs_tm"] >= last7_start]
    if not recent7_time.empty:
        recent7_time_ratio = recent7_time.groupby("user_id").agg(
            user_recent7_hour_mean=("hour", "mean"),
            user_recent7_active_days=("acs_tm", lambda x: x.dt.date.nunique()),
            user_recent7_morning_ratio=("is_morning", "mean"),
            user_recent7_evening_ratio=("is_evening", "mean"),
        ).reset_index()
        data = data.merge(recent7_time_ratio, on="user_id", how="left")

    # Day-offset activity near prediction date.
    day1_start = pred_date - pd.Timedelta(days=1)
    day2_start = pred_date - pd.Timedelta(days=2)
    day3_start = pred_date - pd.Timedelta(days=3)
    prev1 = hist_df[hist_df["acs_tm"] >= day1_start]
    prev2_only = hist_df[(hist_df["acs_tm"] >= day2_start) & (hist_df["acs_tm"] < day1_start)]
    prev3_only = hist_df[(hist_df["acs_tm"] >= day3_start) & (hist_df["acs_tm"] < day2_start)]
    near_day_features = [
        (prev1.groupby("user_id").size().rename("user_prev1d_cnt").reset_index(), ["user_id"]),
        (prev2_only.groupby("user_id").size().rename("user_prev2d_cnt").reset_index(), ["user_id"]),
        (prev3_only.groupby("user_id").size().rename("user_prev3d_cnt").reset_index(), ["user_id"]),
        (prev1.groupby(["user_id", "item_id"]).size().rename("user_item_prev1d_cnt").reset_index(), ["user_id", "item_id"]),
        (prev2_only.groupby(["user_id", "item_id"]).size().rename("user_item_prev2d_cnt").reset_index(), ["user_id", "item_id"]),
        (prev1.groupby("item_id").size().rename("item_prev1d_cnt").reset_index(), ["item_id"]),
        (prev2_only.groupby("item_id").size().rename("item_prev2d_cnt").reset_index(), ["item_id"]),
    ]
    for feat, keys in near_day_features:
        data = data.merge(feat, on=keys, how="left")

    # Same-weekday action and item-action preferences.
    parts_for_time = data["item_id"].str.split("|", expand=True)
    data["cand_action_for_time"] = parts_for_time[0]
    same_weekday_action = (
        same_weekday.groupby(["user_id", "action_typ"])
        .size()
        .rename("user_action_same_weekday_cnt")
        .reset_index()
    )
    same_weekday_item_action = (
        same_weekday.groupby(["item_id", "action_typ"])
        .size()
        .rename("item_action_same_weekday_cnt")
        .reset_index()
    )
    data = data.merge(
        same_weekday_action,
        left_on=["user_id", "cand_action_for_time"],
        right_on=["user_id", "action_typ"],
        how="left",
    ).drop(columns=["action_typ"], errors="ignore")
    data = data.merge(
        same_weekday_item_action,
        left_on=["item_id", "cand_action_for_time"],
        right_on=["item_id", "action_typ"],
        how="left",
    ).drop(columns=["action_typ"], errors="ignore")
    data = data.drop(columns=["cand_action_for_time"], errors="ignore")

    parts = data["item_id"].str.split("|", expand=True)
    data["cand_action"] = parts[0]
    data["cand_prod"] = parts[1]
    data["cand_sub"] = parts[2]
    data["cand_rsk"] = parts[3]

    data["same_last_rsk"] = (data["cand_rsk"] == data["last_rsk"]).astype("int8")
    data["same_last_prod"] = (data["cand_prod"] == data["last_prod"]).astype("int8")
    data["same_last_sub"] = (data["cand_sub"] == data["last_sub"]).astype("int8")
    data["is_last_item"] = (data["item_id"] == data["last_item"]).astype("int8")
    data["cand_is_no_activity"] = (data["item_id"] == NO_ACTIVITY_ITEM).astype("int8")
    data["cand_rsk_num"] = data["cand_rsk"].map(rsk_map).fillna(0).astype("int8")
    data["last_rsk_num"] = data["last_rsk"].map(rsk_map).fillna(0).astype("int8")
    data["cand_rsk_minus_last"] = (data["cand_rsk_num"] - data["last_rsk_num"]).astype("int8")

    # Recent sequence summaries: last 5 actions and risk trend per user.
    recent5 = hist_df.sort_values("acs_tm").groupby("user_id").tail(5).copy()
    action_pivot = (
        recent5.assign(_v=1)
        .pivot_table(index="user_id", columns="action_typ", values="_v", aggfunc="sum", fill_value=0)
        .reset_index()
    )
    action_rename = {
        "浏览详情": "last5_view_cnt",
        "浏览持仓": "last5_hold_cnt",
        "收藏": "last5_fav_cnt",
        "购买": "last5_buy_cnt",
        "赎回": "last5_redeem_cnt",
        "线下接触": "last5_offline_cnt",
        "参与活动": "last5_activity_cnt",
    }
    action_pivot = action_pivot.rename(columns={k: v for k, v in action_rename.items() if k in action_pivot.columns})
    keep_cols = ["user_id"] + [v for v in action_rename.values() if v in action_pivot.columns]
    action_pivot = action_pivot[keep_cols]
    data = data.merge(action_pivot, on="user_id", how="left")

    recent5["rsk_num"] = recent5["rsk_lvl"].map(rsk_map).fillna(0).astype("int8")
    recent5_stats = recent5.groupby("user_id").agg(
        last5_rsk_mean=("rsk_num", "mean"),
        last5_rsk_max=("rsk_num", "max"),
        last5_rsk_min=("rsk_num", "min"),
        last5_unique_sub_cnt=("prod_sub_typ", "nunique"),
        last5_unique_rsk_cnt=("rsk_lvl", "nunique"),
    ).reset_index()
    data = data.merge(recent5_stats, on="user_id", how="left")
    data["cand_rsk_minus_last5_mean"] = data["cand_rsk_num"] - data["last5_rsk_mean"].fillna(0)

    recent5_key_cnt = (
        recent5.assign(sub_rsk_key=recent5["prod_sub_typ"] + "|" + recent5["rsk_lvl"])
        .groupby(["user_id", "sub_rsk_key"])
        .size()
        .rename("recent_same_sub_rsk_cnt_5")
        .reset_index()
    )
    data["cand_sub_rsk_key"] = data["cand_sub"] + "|" + data["cand_rsk"]
    data = data.merge(
        recent5_key_cnt,
        left_on=["user_id", "cand_sub_rsk_key"],
        right_on=["user_id", "sub_rsk_key"],
        how="left",
    )
    data = data.drop(columns=["sub_rsk_key"], errors="ignore")

    # Product-sub-risk behavior conversion features in recent windows.
    hist_df = hist_df.copy()
    hist_df["sub_rsk_key"] = hist_df["prod_sub_typ"] + "|" + hist_df["rsk_lvl"]
    data["cand_sub_rsk_key"] = data["cand_sub"] + "|" + data["cand_rsk"]

    action_feature_names = {
        "浏览详情": "view",
        "浏览持仓": "hold",
        "收藏": "fav",
        "购买": "buy",
        "赎回": "redeem",
    }
    for days in [3, 7]:
        start = pred_date - pd.Timedelta(days=days)
        tmp = hist_df[hist_df["acs_tm"] >= start]
        for action_name, short_name in action_feature_names.items():
            part = tmp[tmp["action_typ"] == action_name]
            cnt = (
                part.groupby(["user_id", "sub_rsk_key"])
                .size()
                .rename(f"user_sub_rsk_{short_name}_cnt_{days}d")
                .reset_index()
            )
            data = data.merge(
                cnt,
                left_on=["user_id", "cand_sub_rsk_key"],
                right_on=["user_id", "sub_rsk_key"],
                how="left",
            )
            data = data.drop(columns=["sub_rsk_key"], errors="ignore")

    # Low-frequency but state-changing events: last buy/redeem and their risk levels.
    for action_name, prefix in [("购买", "buy"), ("赎回", "redeem")]:
        part = hist_df[hist_df["action_typ"] == action_name].sort_values("acs_tm")
        if part.empty:
            data[f"days_since_last_{prefix}"] = 999
            data[f"last_{prefix}_rsk_num"] = 0
            data[f"same_sub_rsk_as_last_{prefix}"] = 0
            continue
        last_action = (
            part.groupby("user_id")
            .tail(1)[["user_id", "acs_tm", "prod_sub_typ", "rsk_lvl"]]
            .rename(columns={
                "acs_tm": f"last_{prefix}_tm",
                "prod_sub_typ": f"last_{prefix}_sub",
                "rsk_lvl": f"last_{prefix}_rsk",
            })
        )
        last_action[f"days_since_last_{prefix}"] = (pred_date - last_action[f"last_{prefix}_tm"]).dt.days
        last_action[f"last_{prefix}_rsk_num"] = last_action[f"last_{prefix}_rsk"].map(rsk_map).fillna(0).astype("int8")
        last_action = last_action.drop(columns=[f"last_{prefix}_tm"])
        data = data.merge(last_action, on="user_id", how="left")
        data[f"same_sub_rsk_as_last_{prefix}"] = (
            (data["cand_sub"] == data[f"last_{prefix}_sub"]) &
            (data["cand_rsk"] == data[f"last_{prefix}_rsk"])
        ).astype("int8")

    data["candidate_buy_after_view"] = (
        (data["cand_action"] == "购买") &
        (data["user_sub_rsk_view_cnt_7d"].fillna(0) > 0)
    ).astype("int8")
    data["candidate_buy_after_fav"] = (
        (data["cand_action"] == "购买") &
        (data["user_sub_rsk_fav_cnt_7d"].fillna(0) > 0)
    ).astype("int8")
    data["candidate_hold_after_buy"] = (
        (data["cand_action"] == "浏览持仓") &
        (data["same_sub_rsk_as_last_buy"].fillna(0) > 0) &
        (data["days_since_last_buy"].fillna(999) <= 31)
    ).astype("int8")
    data["candidate_redeem_after_hold"] = (
        (data["cand_action"] == "赎回") &
        (data["user_sub_rsk_hold_cnt_7d"].fillna(0) > 0)
    ).astype("int8")
    data["candidate_buy_after_redeem"] = (
        (data["cand_action"] == "购买") &
        (data["days_since_last_redeem"].fillna(999) <= 31)
    ).astype("int8")
    data["candidate_buy_higher_risk_after_redeem"] = (
        (data["candidate_buy_after_redeem"] > 0) &
        (data["cand_rsk_num"] > data["last_redeem_rsk_num"].fillna(0))
    ).astype("int8")
    data["user_inactive_1d"] = (data["user_cnt_1d"].fillna(0) == 0).astype("int8")
    data["user_inactive_3d"] = (data["user_cnt_3d"].fillna(0) == 0).astype("int8")
    data["user_inactive_7d"] = (data["user_cnt_7d"].fillna(0) == 0).astype("int8")
    data["no_activity_if_inactive_3d"] = (
        (data["cand_is_no_activity"] > 0) &
        (data["user_inactive_3d"] > 0)
    ).astype("int8")
    data["no_activity_if_inactive_7d"] = (
        (data["cand_is_no_activity"] > 0) &
        (data["user_inactive_7d"] > 0)
    ).astype("int8")

    data["score_rule"] = (
        10.0 * data["user_item_cnt_1d"].fillna(0) +
        7.0 * data["user_item_cnt_3d"].fillna(0) +
        5.0 * data["user_item_cnt_7d"].fillna(0) +
        2.0 * data["user_item_cnt"].fillna(0) +
        2.0 * data["is_last_item"].fillna(0) +
        1.5 * data["same_last_rsk"].fillna(0) +
        1.5 * data["same_last_sub"].fillna(0) +
        2.0 * data["candidate_buy_after_view"].fillna(0) +
        2.0 * data["candidate_buy_after_fav"].fillna(0) +
        1.5 * data["candidate_hold_after_buy"].fillna(0) +
        1.5 * data["candidate_redeem_after_hold"].fillna(0) +
        0.8 * data["no_activity_if_inactive_3d"].fillna(0) +
        1.2 * data["no_activity_if_inactive_7d"].fillna(0) +
        0.03 * data["item_cnt_7d"].fillna(0) +
        0.01 * data["item_global_cnt"].fillna(0)
    )

    for col in data.columns:
        if col == "user_id" or data[col].dtype == "object":
            continue
        if pd.api.types.is_float_dtype(data[col]):
            data[col] = data[col].astype("float32")
        elif pd.api.types.is_integer_dtype(data[col]):
            data[col] = data[col].astype("int32")

    return data.fillna(0)


def add_labels_and_sample(data, label_df, all_train_users=None, hist_df=None, pred_date=PRED_DATE):
    y = label_df[["user_id", "item_id"]].drop_duplicates().copy()

    if all_train_users is not None:
        active_label_users = set(label_df["user_id"].astype(str).unique())
        all_train_users = set(pd.Series(all_train_users).astype(str).unique())
        no_activity_users = sorted(all_train_users - active_label_users)

        if no_activity_users:
            no_y = pd.DataFrame({
                "user_id": no_activity_users,
                "item_id": NO_ACTIVITY_ITEM,
            })
            y = pd.concat([y, no_y], ignore_index=True)
            print(
                "added no-activity positive labels:",
                len(no_y),
                "from march-active users without 4/1 labels:",
                len(no_activity_users),
                flush=True,
            )
        else:
            print("added no-activity positive labels: 0", flush=True)

    y["label"] = 1
    data = data.merge(y, on=["user_id", "item_id"], how="left")
    data["label"] = data["label"].fillna(0).astype("int8")

    pos = data[data["label"] == 1]
    neg = data[data["label"] == 0]
    neg_n = min(len(neg), max(len(pos) * NEG_PER_POS, 200_000))
    neg = neg.sample(n=neg_n, random_state=42) if len(neg) > neg_n else neg
    out = pd.concat([pos, neg], axis=0).sample(frac=1, random_state=42)
    if len(out) > MAX_TRAIN_ROWS:
        pos = out[out["label"] == 1]
        neg = out[out["label"] == 0]
        neg_n = max(MAX_TRAIN_ROWS - len(pos), 0)
        neg = neg.sample(n=min(neg_n, len(neg)), random_state=43)
        out = pd.concat([pos, neg], axis=0).sample(frac=1, random_state=43)
    return out.reset_index(drop=True)


def encode_categories(train_data, test_data):
    cat_cols = [
        "item_id", "last_action", "last_prod", "last_sub", "last_rsk", "last_item",
        "cand_action", "cand_prod", "cand_sub", "cand_rsk",
        "cand_sub_rsk_key",
        "last_buy_sub", "last_buy_rsk",
        "last_redeem_sub", "last_redeem_rsk",
    ]
    for col in cat_cols:
        if col not in train_data.columns:
            train_data[col] = ""
        if col not in test_data.columns:
            test_data[col] = ""
        train_data[col] = train_data[col].fillna("").astype(str)
        test_data[col] = test_data[col].fillna("").astype(str)
        values = pd.concat([train_data[col], test_data[col]], axis=0).unique()
        mapper = {v: i for i, v in enumerate(values)}
        train_data[col] = train_data[col].map(mapper).astype("int32")
        test_data[col] = test_data[col].map(mapper).astype("int32")
    return train_data, test_data


def make_submission(test_data):
    sub = test_data[["user_id", "item_id_raw", "score"]].copy()
    sub = sub.sort_values(["user_id", "score"], ascending=[True, False])
    sub["index"] = sub.groupby("user_id").cumcount() + 1
    sub = sub[sub["index"] <= 20].copy()

    parts = sub["item_id_raw"].str.split("|", expand=True)
    sub["action_typ"] = parts[0]
    sub["prod_typ"] = parts[1]
    sub["prod_sub_typ"] = parts[2]
    sub["rsk_lvl"] = parts[3]

    pred = sub[["user_id", "action_typ", "prod_typ", "prod_sub_typ", "rsk_lvl", "index"]].copy()
    pred["index"] = pred["index"].astype(int)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    pred.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")

    cnt = pred.groupby("user_id").size()
    print("saved:", OUT_PATH, flush=True)
    print("prediction shape:", pred.shape, flush=True)
    print("rows per user min/max:", cnt.min(), cnt.max(), flush=True)
    assert cnt.min() == 20
    assert cnt.max() == 20


def write_and_print(lines, path=DIAGNOSTIC_LOG_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            print(line, flush=True)
            f.write(str(line) + "\n")


def log_model_diagnostics(model, feature_cols, train_data, test_data, params, num_boost_round):
    lines = []
    lines.append("==== model diagnostics ====")
    lines.append(f"params={params}")
    lines.append(f"num_boost_round={num_boost_round}")
    lines.append(f"train_rows={len(train_data)} test_rows={len(test_data)}")
    lines.append("label_distribution:")
    lines.append(str(train_data["label"].value_counts(dropna=False)))

    if "model_score" in test_data.columns:
        lines.append("test_model_score_describe:")
        lines.append(str(test_data["model_score"].describe()))
    if "score" in test_data.columns:
        lines.append("test_final_score_describe:")
        lines.append(str(test_data["score"].describe()))

    try:
        gain = model.feature_importance(importance_type="gain")
        split = model.feature_importance(importance_type="split")
        imp = (
            pd.DataFrame({
                "feature": feature_cols,
                "gain": gain,
                "split": split,
            })
            .sort_values("gain", ascending=False)
            .head(40)
        )
        lines.append("top_feature_importance_gain:")
        lines.append(imp.to_string(index=False))
    except Exception as exc:
        lines.append(f"feature importance failed: {repr(exc)}")

    try:
        top = test_data[["user_id", "item_id_raw", "score"]].copy()
        top = top.sort_values(["user_id", "score"], ascending=[True, False])
        top["rank"] = top.groupby("user_id").cumcount() + 1
        top20 = top[top["rank"] <= 20].copy()
        parts = top20["item_id_raw"].str.split("|", expand=True)
        top20["action_typ"] = parts[0]
        top20["prod_typ"] = parts[1]
        top20["prod_sub_typ"] = parts[2]
        top20["rsk_lvl"] = parts[3]
        lines.append("top20_action_distribution:")
        lines.append(str(top20["action_typ"].value_counts(dropna=False).head(20)))
        lines.append("top20_rsk_distribution:")
        lines.append(str(top20["rsk_lvl"].value_counts(dropna=False).head(20)))
        no_activity_cnt = int((top20["item_id_raw"] == NO_ACTIVITY_ITEM).sum())
        lines.append(f"top20_no_activity_rows={no_activity_cnt}")
        lines.append(f"top20_no_activity_user_ratio={(top20.groupby('user_id')['item_id_raw'].apply(lambda x: (x == NO_ACTIVITY_ITEM).any()).mean()):.6f}")
    except Exception as exc:
        lines.append(f"top20 distribution failed: {repr(exc)}")

    write_and_print(lines)


def mean_ndcg_at_20(scored_df):
    top = scored_df[["user_id", "label", "score"]].copy()
    top = top.sort_values(["user_id", "score"], ascending=[True, False])
    top["rank"] = top.groupby("user_id").cumcount() + 1
    top20 = top[top["rank"] <= 20].copy()
    top20["gain"] = top20["label"] / np.log2(top20["rank"] + 1)
    dcg = top20.groupby("user_id")["gain"].sum()

    pos_cnt = scored_df.groupby("user_id")["label"].sum()
    pos_cnt = pos_cnt[pos_cnt > 0]
    if pos_cnt.empty:
        return 0.0

    discounts = np.array([1.0 / np.log2(i + 2) for i in range(20)], dtype=np.float64)
    idcg = pos_cnt.apply(lambda x: discounts[: int(min(x, 20))].sum())
    ndcg = (dcg.reindex(idcg.index).fillna(0.0) / idcg).mean()
    return float(ndcg)


def sample_for_tuning(df, max_rows, random_state):
    if len(df) <= max_rows:
        return df
    pos = df[df["label"] == 1]
    neg = df[df["label"] == 0]
    pos_n = min(len(pos), max_rows // 5)
    neg_n = min(len(neg), max_rows - pos_n)
    if pos_n < len(pos):
        pos = pos.sample(n=pos_n, random_state=random_state)
    if neg_n < len(neg):
        neg = neg.sample(n=neg_n, random_state=random_state)
    out = pd.concat([pos, neg], axis=0)
    return out.sample(frac=1.0, random_state=random_state).reset_index(drop=True)


def tune_lgb_params(train_data, feature_cols, base_params, search_space=None, tag="model"):
    if not ENABLE_TUNING:
        return base_params

    user_hash = pd.util.hash_pandas_object(train_data["user_id"], index=False).astype("uint64")
    valid_mask = (user_hash % TUNE_VALID_USER_MOD) == TUNE_VALID_USER_REM
    tr_df = train_data.loc[~valid_mask].copy()
    va_df = train_data.loc[valid_mask].copy()

    if va_df["label"].sum() == 0 or tr_df["label"].sum() == 0:
        print("skip tuning: train/valid split has no positive labels", flush=True)
        return base_params

    tr_df = sample_for_tuning(tr_df, TUNE_TRAIN_MAX_ROWS, random_state=52)
    va_df = sample_for_tuning(va_df, TUNE_VALID_MAX_ROWS, random_state=53)

    X_tr = tr_df[feature_cols].replace([np.inf, -np.inf], 0).fillna(0).astype("float32")
    y_tr = tr_df["label"].astype(int)
    X_va = va_df[feature_cols].replace([np.inf, -np.inf], 0).fillna(0).astype("float32")

    pos = int(y_tr.sum())
    neg = int(len(y_tr) - pos)
    tune_spw = neg / max(pos, 1)

    if search_space is None:
        search_space = [
            {"learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 120, "num_boost_round": 160},
            {"learning_rate": 0.04, "num_leaves": 31, "min_data_in_leaf": 80, "num_boost_round": 220},
        ]

    print(f"tuning {tag} train:", tr_df.shape, "valid:", va_df.shape, flush=True)
    best_score = -1.0
    best_cfg = None
    rows = []

    for i, cfg in enumerate(search_space, start=1):
        params = dict(base_params)
        params.update({
            "learning_rate": cfg["learning_rate"],
            "num_leaves": cfg["num_leaves"],
            "min_data_in_leaf": cfg["min_data_in_leaf"],
            "scale_pos_weight": tune_spw,
        })
        train_set = lgb.Dataset(X_tr, label=y_tr, free_raw_data=True)
        model = lgb.train(params, train_set, num_boost_round=cfg["num_boost_round"])
        scored = va_df[["user_id", "label"]].copy()
        scored["score"] = model.predict(X_va)
        ndcg = mean_ndcg_at_20(scored)
        rows.append((ndcg, cfg))
        print(f"tune {tag} {i}/{len(search_space)} ndcg@20={ndcg:.6f} cfg={cfg}", flush=True)

        if ndcg > best_score:
            best_score = ndcg
            best_cfg = cfg

    tuned = dict(base_params)
    tuned.update({
        "learning_rate": best_cfg["learning_rate"],
        "num_leaves": best_cfg["num_leaves"],
        "min_data_in_leaf": best_cfg["min_data_in_leaf"],
    })
    tuned["_num_boost_round"] = best_cfg["num_boost_round"]

    os.makedirs(os.path.dirname(TUNING_LOG_PATH), exist_ok=True)
    with open(TUNING_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(f"[{tag}]\n")
        f.write(f"best_ndcg@20={best_score:.8f}\n")
        f.write(f"best_cfg={best_cfg}\n")
        for ndcg, cfg in sorted(rows, key=lambda x: x[0], reverse=True):
            f.write(f"{ndcg:.8f}\t{cfg}\n")

    print(f"best tuning {tag}:", best_score, best_cfg, flush=True)
    return tuned


def tune_blend_weights(train_data, feature_cols, params_a, rounds_a, params_b, rounds_b):
    user_hash = pd.util.hash_pandas_object(train_data["user_id"], index=False).astype("uint64")
    valid_mask = (user_hash % TUNE_VALID_USER_MOD) == TUNE_VALID_USER_REM
    tr_df = train_data.loc[~valid_mask].copy()
    va_df = train_data.loc[valid_mask].copy()

    if va_df["label"].sum() == 0 or tr_df["label"].sum() == 0:
        return MODEL_A_WEIGHT, MODEL_B_WEIGHT, RULE_WEIGHT

    tr_df = sample_for_tuning(tr_df, BLEND_TRAIN_MAX_ROWS, random_state=62)
    va_df = sample_for_tuning(va_df, BLEND_VALID_MAX_ROWS, random_state=63)

    X_tr = tr_df[feature_cols].replace([np.inf, -np.inf], 0).fillna(0).astype("float32")
    y_tr = tr_df["label"].astype(int)
    X_va = va_df[feature_cols].replace([np.inf, -np.inf], 0).fillna(0).astype("float32")

    pos = int(y_tr.sum())
    neg = int(len(y_tr) - pos)
    local_spw = neg / max(pos, 1)
    pa = dict(params_a)
    pb = dict(params_b)
    pa["scale_pos_weight"] = local_spw
    pb["scale_pos_weight"] = local_spw

    print("blend tuning train:", tr_df.shape, "valid:", va_df.shape, flush=True)
    model_a = lgb.train(pa, lgb.Dataset(X_tr, label=y_tr, free_raw_data=True), num_boost_round=rounds_a)
    model_b = lgb.train(pb, lgb.Dataset(X_tr, label=y_tr, free_raw_data=True), num_boost_round=rounds_b)

    scored = va_df[["user_id", "label"]].copy()
    pred_a = model_a.predict(X_va)
    pred_b = model_b.predict(X_va)
    rule_rank = va_df["score_rule"].rank(pct=True).to_numpy()

    grids = [
        (0.58, 0.34, 0.08),
        (0.50, 0.45, 0.05),
        (0.45, 0.50, 0.05),
        (0.62, 0.35, 0.03),
        (0.50, 0.50, 0.00),
    ]
    best_score = -1.0
    best_weights = (MODEL_A_WEIGHT, MODEL_B_WEIGHT, RULE_WEIGHT)
    lines = ["[blend]"]
    for wa, wb, wr in grids:
        scored["score"] = wa * pred_a + wb * pred_b + wr * rule_rank
        ndcg = mean_ndcg_at_20(scored)
        lines.append(f"{ndcg:.8f}\tA={wa},B={wb},rule={wr}")
        print(f"blend tune ndcg@20={ndcg:.6f} weights A={wa} B={wb} rule={wr}", flush=True)
        if ndcg > best_score:
            best_score = ndcg
            best_weights = (wa, wb, wr)

    lines.append(f"best_blend={best_score:.8f}\tA={best_weights[0]},B={best_weights[1]},rule={best_weights[2]}")
    with open(TUNING_LOG_PATH, "a", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")
    print("best blend:", best_score, best_weights, flush=True)
    return best_weights


def main():
    print("loading data", flush=True)
    history_train = load_data(TRAIN_PATH, HISTORY_START, PRED_DATE)
    label_train = load_data(TRAIN_PATH, PRED_DATE, PRED_NEXT_DATE)
    history_test = load_data(TEST_PATH, HISTORY_START, PRED_DATE)
    all_test_users = load_user_ids(TEST_PATH)

    print("history_train:", history_train.shape, flush=True)
    print("label_train:", label_train.shape, flush=True)
    print("history_test:", history_test.shape, flush=True)
    print_month_counts("history_train", history_train)
    print_month_counts("label_train", label_train)
    print_month_counts("history_test", history_test)

    train_users = history_train["user_id"].unique()
    test_users = all_test_users
    print("train users:", len(train_users), "test users:", len(test_users), flush=True)

    train_cand = build_candidates(history_train, train_users, label_df=label_train)
    test_cand = build_candidates(history_test, test_users, label_df=None)
    print("train candidates:", train_cand.shape, "test candidates:", test_cand.shape, flush=True)

    train_data = build_features(history_train, train_cand, PRED_DATE)
    test_data = build_features(history_test, test_cand, PRED_DATE)
    print("feature data:", train_data.shape, test_data.shape, flush=True)

    train_data = add_labels_and_sample(
        train_data,
        label_train,
        all_train_users=train_users,
        hist_df=history_train,
        pred_date=PRED_DATE,
    )
    print("sampled train data:", train_data.shape, flush=True)
    print(train_data["label"].value_counts(), flush=True)

    train_data["item_id_raw"] = train_data["item_id"]
    test_data["item_id_raw"] = test_data["item_id"]

    train_data, test_data = encode_categories(train_data, test_data)

    drop_cols = ["user_id", "label", "item_id_raw"]
    feature_cols = [c for c in train_data.columns if c not in drop_cols]

    X_train = train_data[feature_cols].replace([np.inf, -np.inf], 0).fillna(0).astype("float32")
    y_train = train_data["label"].astype(int)
    X_test = test_data[feature_cols].replace([np.inf, -np.inf], 0).fillna(0).astype("float32")

    pos = int(y_train.sum())
    neg = int(len(y_train) - pos)
    scale_pos_weight = neg / max(pos, 1)

    print("training rows:", X_train.shape, "test rows:", X_test.shape, flush=True)
    print("pos:", pos, "neg:", neg, "scale_pos_weight:", scale_pos_weight, flush=True)

    base_params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.04,
        "num_leaves": 31,
        "max_depth": -1,
        "min_data_in_leaf": 100,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l1": 0.1,
        "lambda_l2": 1.0,
        "scale_pos_weight": scale_pos_weight,
        "seed": 42,
        "num_threads": 2,
        "verbosity": 1,
    }
    if os.path.exists(TUNING_LOG_PATH):
        os.remove(TUNING_LOG_PATH)

    search_space_a = [
        {"learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 120, "num_boost_round": 160},
        {"learning_rate": 0.04, "num_leaves": 31, "min_data_in_leaf": 80, "num_boost_round": 220},
    ]
    search_space_b = [
        {"learning_rate": 0.035, "num_leaves": 63, "min_data_in_leaf": 120, "num_boost_round": 220},
        {"learning_rate": 0.03, "num_leaves": 63, "min_data_in_leaf": 160, "num_boost_round": 280},
    ]

    tuned_params_a = tune_lgb_params(train_data, feature_cols, base_params, search_space_a, tag="model_a")
    num_boost_round_a = tuned_params_a.pop("_num_boost_round", 220)

    params_b_base = dict(base_params)
    params_b_base.update({
        "feature_fraction": 0.9,
        "bagging_fraction": 0.75,
        "lambda_l1": 0.05,
        "lambda_l2": 1.5,
        "seed": 202,
    })
    tuned_params_b = tune_lgb_params(train_data, feature_cols, params_b_base, search_space_b, tag="model_b")
    num_boost_round_b = tuned_params_b.pop("_num_boost_round", 260)

    blend_a, blend_b, blend_rule = tune_blend_weights(
        train_data,
        feature_cols,
        tuned_params_a,
        num_boost_round_a,
        tuned_params_b,
        num_boost_round_b,
    )

    print("training model_a", tuned_params_a, "rounds:", num_boost_round_a, flush=True)
    model_a = lgb.train(
        tuned_params_a,
        lgb.Dataset(X_train, label=y_train, free_raw_data=True),
        num_boost_round=num_boost_round_a,
    )

    print("training model_b", tuned_params_b, "rounds:", num_boost_round_b, flush=True)
    model_b = lgb.train(
        tuned_params_b,
        lgb.Dataset(X_train, label=y_train, free_raw_data=True),
        num_boost_round=num_boost_round_b,
    )

    try:
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        model_a.save_model(MODEL_A_PATH)
        model_b.save_model(MODEL_B_PATH)
        model_a.save_model(MODEL_PATH)
        print("model_a saved:", MODEL_A_PATH, flush=True)
        print("model_b saved:", MODEL_B_PATH, flush=True)
    except Exception as exc:
        print("warning: save model failed:", repr(exc), flush=True)

    preds_a = []
    preds_b = []
    batch_size = 500_000
    for start in range(0, len(X_test), batch_size):
        end = min(start + batch_size, len(X_test))
        print(f"predicting rows {start}:{end}", flush=True)
        batch = X_test.iloc[start:end]
        preds_a.append(model_a.predict(batch))
        preds_b.append(model_b.predict(batch))
    test_data["model_score_a"] = np.concatenate(preds_a)
    test_data["model_score_b"] = np.concatenate(preds_b)
    test_data["model_score"] = (
        blend_a * test_data["model_score_a"] +
        blend_b * test_data["model_score_b"]
    ) / max(blend_a + blend_b, 1e-12)
    rule_rank = test_data["score_rule"].rank(pct=True)
    test_data["score"] = (
        blend_a * test_data["model_score_a"] +
        blend_b * test_data["model_score_b"] +
        blend_rule * rule_rank
    )
    print(f"final blend weights: A={blend_a}, B={blend_b}, rule={blend_rule}", flush=True)
    log_model_diagnostics(model_a, feature_cols, train_data, test_data, tuned_params_a, num_boost_round_a)

    make_submission(test_data)


if __name__ == "__main__":
    main()
