import os
import pickle
import subprocess
import sys
from collections import defaultdict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WHEELHOUSE = os.path.join(SCRIPT_DIR, "wheelhouse")
RUNTIME_PACKAGES = "/tmp/packages_v2"


def ensure_runtime_packages():
    try:
        from sklearn.preprocessing import LabelEncoder as _LabelEncoder
        from lightgbm import LGBMClassifier as _LGBMClassifier
        return _LabelEncoder, _LGBMClassifier
    except Exception:
        pass

    if os.path.isdir(RUNTIME_PACKAGES) and RUNTIME_PACKAGES not in sys.path:
        sys.path.insert(0, RUNTIME_PACKAGES)

    try:
        from sklearn.preprocessing import LabelEncoder as _LabelEncoder
        from lightgbm import LGBMClassifier as _LGBMClassifier
        return _LabelEncoder, _LGBMClassifier
    except Exception:
        pass

    if not os.path.isdir(WHEELHOUSE):
        raise RuntimeError(
            f"Missing wheelhouse: {WHEELHOUSE}. Put *.whl files under this directory."
        )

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
        "scikit-learn",
        "lightgbm",
    ])

    if RUNTIME_PACKAGES not in sys.path:
        sys.path.insert(0, RUNTIME_PACKAGES)

    from sklearn.preprocessing import LabelEncoder as _LabelEncoder
    from lightgbm import LGBMClassifier as _LGBMClassifier
    return _LabelEncoder, _LGBMClassifier

import pandas as pd
import numpy as np

LabelEncoder, LGBMClassifier = ensure_runtime_packages()


TRAIN_PATH = "/work/data/task1/dataset_train.csv"
TEST_PATH = "/work/data/task1/dataset_test.csv"

SUBMIT_DIR = "/work/task1/submit"
OUT_PATH = "/work/task1/submit/prediction.csv"
MODEL_PATH = "/work/task1/submit/lgbm_task1_model.pkl"
MODEL_TXT_PATH = "/work/task1/submit/lgbm_task1_model.txt"
BEST_PARAMS_PATH = "/work/task1/submit/lgbm_best_params.txt"

HISTORY_START = "2025-03-01"
PRED_DATE = "2025-04-01"
PRED_NEXT_DATE = "2025-04-02"

ENABLE_GRID_SEARCH = True
GRID_VALID_USER_MOD = 5
GRID_VALID_USER_REM = 0
GRID_MAX_TRAIN_ROWS = 1_500_000
GRID_MAX_VALID_ROWS = 800_000


def detect_time_col(df):
    for col in ["acs_tm", "act_tm"]:
        if col in df.columns:
            return col
    raise KeyError("Cannot find time column. Expected 'acs_tm' or 'act_tm'.")


def load_data(path):
    df = pd.read_csv(path)
    time_col = detect_time_col(df)
    if time_col != "acs_tm":
        df = df.rename(columns={time_col: "acs_tm"})

    df["acs_tm"] = pd.to_datetime(df["acs_tm"])
    df["date"] = df["acs_tm"].dt.date
    df["hour"] = df["acs_tm"].dt.hour.astype("int16")
    df["weekday"] = df["acs_tm"].dt.weekday.astype("int16")
    df["is_weekend"] = df["weekday"].isin([5, 6]).astype("int8")

    for col in ["user_id", "action_typ", "prod_typ", "prod_sub_typ", "rsk_lvl"]:
        if col not in df.columns:
            raise KeyError(f"Missing required column: {col}")
        df[col] = df[col].fillna("").astype(str)

    df["item_id"] = (
        df["action_typ"] + "|" +
        df["prod_typ"] + "|" +
        df["prod_sub_typ"] + "|" +
        df["rsk_lvl"]
    )
    return df


def build_label_df(label_df):
    y = label_df[["user_id", "item_id"]].drop_duplicates().copy()
    y["label"] = 1
    return y


def mode_value(s):
    if len(s) == 0:
        return ""
    return s.value_counts().index[0]


def build_user_features(hist_df, pred_date=PRED_DATE):
    pred_date = pd.to_datetime(pred_date)
    g = hist_df.groupby("user_id")

    user_feat = pd.DataFrame({
        "user_total_cnt": g.size(),
        "user_active_days": g["date"].nunique(),
        "user_hour_mean": g["hour"].mean(),
        "user_weekend_ratio": g["is_weekend"].mean(),
        "user_mode_action": g["action_typ"].agg(mode_value),
        "user_mode_prod": g["prod_typ"].agg(mode_value),
        "user_mode_sub_prod": g["prod_sub_typ"].agg(mode_value),
        "user_mode_rsk": g["rsk_lvl"].agg(mode_value),
    }).reset_index()

    last = hist_df.sort_values("acs_tm").groupby("user_id").tail(1)
    last = last[[
        "user_id", "acs_tm", "action_typ", "prod_typ", "prod_sub_typ",
        "rsk_lvl", "item_id"
    ]].rename(columns={
        "acs_tm": "last_act_tm",
        "action_typ": "last_action",
        "prod_typ": "last_prod",
        "prod_sub_typ": "last_sub_prod",
        "rsk_lvl": "last_rsk",
        "item_id": "last_item_id",
    })
    last["last_day_gap"] = (pred_date - last["last_act_tm"]).dt.days
    user_feat = user_feat.merge(last, on="user_id", how="left")

    for days in [1, 3, 7, 14, 31]:
        start = pred_date - pd.Timedelta(days=days)
        tmp = hist_df[hist_df["acs_tm"] >= start]
        cnt = tmp.groupby("user_id").size().rename(f"user_cnt_{days}d").reset_index()
        user_feat = user_feat.merge(cnt, on="user_id", how="left")

    fill_values = {f"user_cnt_{days}d": 0 for days in [1, 3, 7, 14, 31]}
    fill_values["last_day_gap"] = 999
    user_feat = user_feat.fillna(fill_values)
    return user_feat


def build_item_features(hist_df, pred_date=PRED_DATE):
    pred_date = pd.to_datetime(pred_date)
    item_feat = hist_df.groupby("item_id").size().rename("item_global_cnt").reset_index()

    for days in [1, 3, 7, 14, 31]:
        start = pred_date - pd.Timedelta(days=days)
        tmp = hist_df[hist_df["acs_tm"] >= start]
        cnt = tmp.groupby("item_id").size().rename(f"item_cnt_{days}d").reset_index()
        item_feat = item_feat.merge(cnt, on="item_id", how="left")

    parts = item_feat["item_id"].str.split("|", expand=True)
    item_feat["cand_action"] = parts[0]
    item_feat["cand_prod"] = parts[1]
    item_feat["cand_sub_prod"] = parts[2]
    item_feat["cand_rsk"] = parts[3]
    item_feat = item_feat.fillna(0)
    return item_feat


def top_items_by_group(df, group_col, topn=80):
    tmp = (
        df.groupby([group_col, "item_id"])
        .size()
        .reset_index(name="cnt")
        .sort_values([group_col, "cnt"], ascending=[True, False])
    )
    return tmp.groupby(group_col)["item_id"].apply(lambda x: list(x.head(topn))).to_dict()


def build_candidates(hist_df, topn_global=200, topn_user=100):
    candidates = defaultdict(list)

    global_hot = hist_df["item_id"].value_counts().head(topn_global).index.tolist()

    user_items = (
        hist_df.groupby(["user_id", "item_id"])
        .size()
        .reset_index(name="cnt")
        .sort_values(["user_id", "cnt"], ascending=[True, False])
    )
    for uid, sub in user_items.groupby("user_id"):
        candidates[uid].extend(sub["item_id"].head(topn_user).tolist())

    max_time = hist_df["acs_tm"].max()
    for days, topn in [(1, 60), (3, 80), (7, 100), (14, 100)]:
        recent = hist_df[hist_df["acs_tm"] >= max_time - pd.Timedelta(days=days)]
        recent_items = (
            recent.sort_values("acs_tm", ascending=False)
            .groupby("user_id")["item_id"]
            .apply(lambda x: list(dict.fromkeys(x.tolist()))[:topn])
            .to_dict()
        )
        for uid, items in recent_items.items():
            candidates[uid].extend(items)

    last = (
        hist_df.sort_values("acs_tm")
        .groupby("user_id")
        .tail(1)[["user_id", "rsk_lvl", "prod_typ", "prod_sub_typ"]]
    )
    rsk_hot = top_items_by_group(hist_df, "rsk_lvl", topn=80)
    prod_hot = top_items_by_group(hist_df, "prod_typ", topn=80)
    sub_prod_hot = top_items_by_group(hist_df, "prod_sub_typ", topn=80)

    for row in last.itertuples(index=False):
        candidates[row.user_id].extend(rsk_hot.get(row.rsk_lvl, []))
        candidates[row.user_id].extend(prod_hot.get(row.prod_typ, []))
        candidates[row.user_id].extend(sub_prod_hot.get(row.prod_sub_typ, []))

    rows = []
    for uid in hist_df["user_id"].unique():
        items = candidates.get(uid, [])
        items.extend(global_hot)
        items = list(dict.fromkeys(items))
        for item in items:
            rows.append((uid, item))

    return pd.DataFrame(rows, columns=["user_id", "item_id"]).drop_duplicates()


def build_user_item_features(hist_df, cand_df, pred_date=PRED_DATE):
    pred_date = pd.to_datetime(pred_date)
    feat = cand_df.copy()

    user_item_cnt = (
        hist_df.groupby(["user_id", "item_id"])
        .size()
        .rename("user_item_cnt")
        .reset_index()
    )
    feat = feat.merge(user_item_cnt, on=["user_id", "item_id"], how="left")

    for days in [1, 3, 7, 14, 31]:
        start = pred_date - pd.Timedelta(days=days)
        tmp = hist_df[hist_df["acs_tm"] >= start]
        cnt = (
            tmp.groupby(["user_id", "item_id"])
            .size()
            .rename(f"user_item_cnt_{days}d")
            .reset_index()
        )
        feat = feat.merge(cnt, on=["user_id", "item_id"], how="left")

    last_ui = (
        hist_df.sort_values("acs_tm")
        .groupby(["user_id", "item_id"])
        .tail(1)[["user_id", "item_id", "acs_tm"]]
        .rename(columns={"acs_tm": "user_item_last_tm"})
    )
    last_ui["user_item_last_gap"] = (pred_date - last_ui["user_item_last_tm"]).dt.days
    last_ui = last_ui.drop(columns=["user_item_last_tm"])
    feat = feat.merge(last_ui, on=["user_id", "item_id"], how="left")

    fill_values = {
        "user_item_cnt": 0,
        "user_item_last_gap": 999,
    }
    fill_values.update({f"user_item_cnt_{days}d": 0 for days in [1, 3, 7, 14, 31]})
    feat = feat.fillna(fill_values)
    return feat


def build_dataset(hist_df, label_df=None, pred_date=PRED_DATE):
    cand = build_candidates(hist_df)
    print("candidate shape:", cand.shape)

    user_feat = build_user_features(hist_df, pred_date=pred_date)
    item_feat = build_item_features(hist_df, pred_date=pred_date)
    ui_feat = build_user_item_features(hist_df, cand, pred_date=pred_date)

    data = ui_feat.merge(user_feat, on="user_id", how="left")
    data = data.merge(item_feat, on="item_id", how="left")

    data["same_last_rsk"] = (data["cand_rsk"] == data["last_rsk"]).astype("int8")
    data["same_mode_rsk"] = (data["cand_rsk"] == data["user_mode_rsk"]).astype("int8")
    data["same_last_prod"] = (data["cand_prod"] == data["last_prod"]).astype("int8")
    data["same_last_sub_prod"] = (data["cand_sub_prod"] == data["last_sub_prod"]).astype("int8")
    data["is_last_item"] = (data["item_id"] == data["last_item_id"]).astype("int8")

    data["score_rule"] = (
        10.0 * data["user_item_cnt_1d"].fillna(0) +
        7.0 * data["user_item_cnt_3d"].fillna(0) +
        5.0 * data["user_item_cnt_7d"].fillna(0) +
        2.0 * data["user_item_cnt"].fillna(0) +
        2.0 * data["is_last_item"].fillna(0) +
        1.5 * data["same_last_rsk"].fillna(0) +
        1.5 * data["same_last_sub_prod"].fillna(0) +
        0.03 * data["item_cnt_7d"].fillna(0) +
        0.01 * data["item_global_cnt"].fillna(0)
    )

    if label_df is not None:
        y = build_label_df(label_df)
        data = data.merge(y, on=["user_id", "item_id"], how="left")
        data["label"] = data["label"].fillna(0).astype("int8")

    return data


def encode_categories(train_data, test_data):
    cat_cols = [
        "item_id",
        "last_action", "last_prod", "last_sub_prod", "last_rsk", "last_item_id",
        "user_mode_action", "user_mode_prod", "user_mode_sub_prod", "user_mode_rsk",
        "cand_action", "cand_prod", "cand_sub_prod", "cand_rsk",
    ]
    for col in cat_cols:
        train_data[col] = train_data[col].fillna("").astype(str)
        test_data[col] = test_data[col].fillna("").astype(str)

        le = LabelEncoder()
        le.fit(pd.concat([train_data[col], test_data[col]], axis=0))
        train_data[col] = le.transform(train_data[col]).astype("int32")
        test_data[col] = le.transform(test_data[col]).astype("int32")

    return train_data, test_data


def make_prediction_file(test_data):
    sub = test_data[["user_id", "item_id_raw", "score"]].copy()
    sub = sub.sort_values(["user_id", "score"], ascending=[True, False])
    sub["index"] = sub.groupby("user_id").cumcount() + 1
    sub = sub[sub["index"] <= 20].copy()

    parts = sub["item_id_raw"].str.split("|", expand=True)
    sub["action_typ"] = parts[0]
    sub["prod_typ"] = parts[1]
    sub["prod_sub_typ"] = parts[2]
    sub["rsk_lvl"] = parts[3]

    prediction = sub[[
        "user_id", "action_typ", "prod_typ", "prod_sub_typ", "rsk_lvl", "index"
    ]].copy()
    prediction["index"] = prediction["index"].astype(int)

    os.makedirs(SUBMIT_DIR, exist_ok=True)
    prediction.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")

    cnt = prediction.groupby("user_id").size()
    print("saved:", OUT_PATH)
    print("prediction shape:", prediction.shape)
    print("users:", cnt.shape[0], "min rows:", cnt.min(), "max rows:", cnt.max())
    assert cnt.min() == 20
    assert cnt.max() == 20
    return prediction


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
    idcg_values = {}
    for uid, cnt in pos_cnt.items():
        n = int(min(cnt, 20))
        idcg_values[uid] = discounts[:n].sum()
    idcg = pd.Series(idcg_values)

    ndcg = (dcg.reindex(idcg.index).fillna(0.0) / idcg).mean()
    return float(ndcg)


def sample_rows_by_label(df, max_rows, random_state=42):
    if len(df) <= max_rows:
        return df

    pos = df[df["label"] == 1]
    neg = df[df["label"] == 0]
    keep_pos = pos
    keep_neg_n = max(max_rows - len(keep_pos), 0)
    if keep_neg_n < len(neg):
        keep_neg = neg.sample(n=keep_neg_n, random_state=random_state)
    else:
        keep_neg = neg
    out = pd.concat([keep_pos, keep_neg], axis=0)
    return out.sample(frac=1.0, random_state=random_state).reset_index(drop=True)


def grid_search_lgbm(train_data, feature_cols, base_params):
    if not ENABLE_GRID_SEARCH:
        return base_params

    user_hash = pd.util.hash_pandas_object(train_data["user_id"], index=False).astype("uint64")
    valid_mask = (user_hash % GRID_VALID_USER_MOD) == GRID_VALID_USER_REM

    tr_df = train_data.loc[~valid_mask].copy()
    va_df = train_data.loc[valid_mask].copy()
    tr_df = sample_rows_by_label(tr_df, GRID_MAX_TRAIN_ROWS, random_state=42)
    va_df = sample_rows_by_label(va_df, GRID_MAX_VALID_ROWS, random_state=43)

    X_tr = tr_df[feature_cols].replace([np.inf, -np.inf], 0).fillna(0)
    y_tr = tr_df["label"].astype(int)
    X_va = va_df[feature_cols].replace([np.inf, -np.inf], 0).fillna(0)

    pos = int(y_tr.sum())
    neg = int(len(y_tr) - pos)
    scale_pos_weight = neg / max(pos, 1)

    grid = [
        {"num_leaves": 31, "learning_rate": 0.04, "min_child_samples": 80},
        {"num_leaves": 63, "learning_rate": 0.03, "min_child_samples": 80},
        {"num_leaves": 63, "learning_rate": 0.04, "min_child_samples": 120},
        {"num_leaves": 127, "learning_rate": 0.025, "min_child_samples": 120},
    ]

    best_score = -1.0
    best_params = None
    results = []

    print("grid search train shape:", tr_df.shape, "valid shape:", va_df.shape)
    for i, params in enumerate(grid, start=1):
        cur_params = dict(base_params)
        cur_params.update(params)
        cur_params["n_estimators"] = 350
        cur_params["scale_pos_weight"] = scale_pos_weight

        model = LGBMClassifier(**cur_params)
        model.fit(X_tr, y_tr)

        scored = va_df[["user_id", "label"]].copy()
        scored["score"] = model.predict_proba(X_va)[:, 1]
        score = mean_ndcg_at_20(scored)
        results.append((score, params))
        print(f"grid {i}/{len(grid)} ndcg@20={score:.6f} params={params}")

        if score > best_score:
            best_score = score
            best_params = params

    tuned = dict(base_params)
    tuned.update(best_params)

    os.makedirs(SUBMIT_DIR, exist_ok=True)
    with open(BEST_PARAMS_PATH, "w", encoding="utf-8") as f:
        f.write(f"best_ndcg@20={best_score:.8f}\n")
        f.write(f"best_params={best_params}\n")
        f.write("all_results:\n")
        for score, params in sorted(results, key=lambda x: x[0], reverse=True):
            f.write(f"{score:.8f}\t{params}\n")

    print("best grid ndcg@20:", best_score, "best params:", best_params)
    return tuned


def save_model(model, feature_cols):
    os.makedirs(SUBMIT_DIR, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({
            "model": model,
            "feature_cols": feature_cols,
        }, f)
    try:
        model.booster_.save_model(MODEL_TXT_PATH)
    except Exception as exc:
        print("warning: failed to save LightGBM text model:", repr(exc))
    print("model saved:", MODEL_PATH)
    print("model text saved:", MODEL_TXT_PATH)


def main():
    train_path = TRAIN_PATH
    test_path = TEST_PATH
    if not os.path.exists(train_path):
        raise FileNotFoundError(train_path)
    if not os.path.exists(test_path):
        raise FileNotFoundError(test_path)
    print("train path:", train_path)
    print("test path:", test_path)

    train = load_data(train_path)
    test = load_data(test_path)
    print("raw shapes:", train.shape, test.shape)
    print("train date range:", train["date"].min(), train["date"].max())
    print("test date range:", test["date"].min(), test["date"].max())

    history_train = train[
        (train["acs_tm"] >= HISTORY_START) &
        (train["acs_tm"] < PRED_DATE)
    ].copy()
    label_train = train[
        (train["acs_tm"] >= PRED_DATE) &
        (train["acs_tm"] < PRED_NEXT_DATE)
    ].copy()
    history_test = test[
        (test["acs_tm"] >= HISTORY_START) &
        (test["acs_tm"] < PRED_DATE)
    ].copy()

    print("split shapes:", history_train.shape, label_train.shape, history_test.shape)
    if label_train.empty:
        raise ValueError("label_train is empty. Check date split and input data.")
    if history_test.empty:
        raise ValueError("history_test is empty. Check date split and input data.")

    train_data = build_dataset(history_train, label_df=label_train, pred_date=PRED_DATE)
    test_data = build_dataset(history_test, label_df=None, pred_date=PRED_DATE)
    print("model data shapes:", train_data.shape, test_data.shape)
    print("label distribution:")
    print(train_data["label"].value_counts())

    train_data["item_id_raw"] = train_data["item_id"]
    test_data["item_id_raw"] = test_data["item_id"]

    train_data, test_data = encode_categories(train_data, test_data)

    drop_cols = ["user_id", "label", "item_id_raw", "last_act_tm"]
    feature_cols = [c for c in train_data.columns if c not in drop_cols]

    for col in feature_cols:
        if str(train_data[col].dtype) == "object":
            raise TypeError(f"Feature column is still object dtype: {col}")

    X_train = train_data[feature_cols].replace([np.inf, -np.inf], 0).fillna(0)
    y_train = train_data["label"].astype(int)
    X_test = test_data[feature_cols].replace([np.inf, -np.inf], 0).fillna(0)

    print("feature count:", len(feature_cols))
    print("X_train:", X_train.shape, "X_test:", X_test.shape)

    pos = int(y_train.sum())
    neg = int(len(y_train) - pos)
    scale_pos_weight = neg / max(pos, 1)
    print("pos:", pos, "neg:", neg, "scale_pos_weight:", scale_pos_weight)

    base_params = dict(
        objective="binary",
        n_estimators=900,
        learning_rate=0.03,
        num_leaves=63,
        max_depth=-1,
        min_child_samples=80,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
    )

    tuned_params = grid_search_lgbm(train_data, feature_cols, base_params)
    tuned_params["n_estimators"] = 900

    model = LGBMClassifier(**tuned_params)
    model.fit(X_train, y_train)
    save_model(model, feature_cols)

    test_data["model_score"] = model.predict_proba(X_test)[:, 1]
    rule_rank = test_data["score_rule"].rank(pct=True)
    test_data["score"] = 0.8 * test_data["model_score"] + 0.2 * rule_rank

    prediction = make_prediction_file(test_data)
    print(prediction.head(30))


if __name__ == "__main__":
    main()
