# -*- coding: utf-8 -*-
import json
import math
import os
import re
import sys
import urllib.request


DB_HOST = os.getenv("TASK2_DB_HOST", "")
DB_PORT = int(os.getenv("TASK2_DB_PORT") or "3306")
DB_USER = os.getenv("TASK2_DB_USER", "test_user")
DB_PASSWORD = os.getenv("TASK2_DB_PASSWORD", "")
DB_NAME = os.getenv("TASK2_DB_NAME", "cmb_contest")
BASE_TABLE = os.getenv("TASK2_BASE_TABLE") or "train_base_table"
ACTION_TABLE = os.getenv("TASK2_ACTION_TABLE") or "train_action_table"

ONE_API_URL = os.getenv("ONE_API_URL", "https://one-api-other.nowcoder.com/v1/chat/completions")
ONE_API_KEY = os.getenv("ONE_API_KEY", "")
ONE_API_MODEL = os.getenv("ONE_API_MODEL", "qwen3.6-flash")
ENABLE_LLM = os.getenv("TASK2_ENABLE_LLM", "0") == "1"
ENABLE_LLM_ROUTE = os.getenv("TASK2_ENABLE_LLM_ROUTE", "1") == "1"
ENABLE_LLM_FIRST = os.getenv("TASK2_ENABLE_LLM_FIRST", "1") == "1"

SESSION_VIEWS = {}
LAST_USER_ID = None
STATE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "task2_session_state.json")

CURRENT_YEAR = 2025
CURRENT_MONTH = 3
DEFAULT_INFLATION = 0.02
DEFAULT_RETURN = 0.02
DEFAULT_LIFE_EXPECTANCY = 80

PRODUCTS = [
    {"name": "现金理财", "risk": 1, "risk_levels": [1], "ret": 0.015, "ret_min": 0.015, "ret_mid": 0.015, "ret_max": 0.015, "term": "灵活申赎", "use_case": "流动性储备、应急资金、短期收支平衡"},
    {"name": "定期存款", "risk": 1, "risk_levels": [1], "ret": 0.020, "ret_min": 0.020, "ret_mid": 0.020, "ret_max": 0.020, "term": "5年", "use_case": "低风险保底资产"},
    {"name": "短债类产品", "risk": 2, "risk_levels": [2], "ret": 0.024, "ret_min": 0.021, "ret_mid": 0.024, "ret_max": 0.027, "term": "2年", "use_case": "稳健增值、低波动配置"},
    {"name": "固收+产品", "risk": 3, "risk_levels": [3], "ret": 0.0425, "ret_min": 0.005, "ret_mid": 0.0425, "ret_max": 0.080, "term": "建议持有2年以上", "use_case": "养老金缺口弥补、长期稳健增值"},
    {"name": "权益类产品", "risk": 4, "risk_levels": [4, 5], "ret": 0.060, "ret_min": -0.040, "ret_mid": 0.060, "ret_max": 0.160, "term": "建议持有5年以上", "use_case": "长期收益增强、适合高风险且距退休较远客户"},
    {"name": "年金险", "risk": 1, "risk_levels": [1], "ret": 0.025, "ret_min": 0.025, "ret_mid": 0.025, "ret_max": 0.025, "term": "退休后起领，直至身故", "use_case": "长寿风险对冲、终身现金流"},
]


def safe_table(name):
    name = str(name or "").strip().strip("`")
    if not re.fullmatch(r"[A-Za-z0-9_]+", name):
        raise ValueError("bad table name")
    return f"`{name}`"


BASE = safe_table(BASE_TABLE)
ACTION = safe_table(ACTION_TABLE)


def db_conn():
    import pymysql

    return pymysql.connect(
        host=DB_HOST,
        port=DB_PORT,
        user=DB_USER,
        password=DB_PASSWORD,
        database=DB_NAME,
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor,
        connect_timeout=3,
        read_timeout=8,
        write_timeout=8,
    )


def query_one(sql, params=()):
    c = db_conn()
    try:
        with c.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchone()
    finally:
        c.close()


def scalar(sql, params=()):
    row = query_one(sql, params)
    if not row:
        return None
    return next(iter(row.values()))


def load_session_state():
    global SESSION_VIEWS, LAST_USER_ID
    try:
        with open(STATE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data.get("views"), dict):
            SESSION_VIEWS = data["views"]
        last_user = data.get("last_user_id")
        if isinstance(last_user, str) and re.fullmatch(r"V\d{6}", last_user, re.I):
            LAST_USER_ID = last_user.upper()
    except Exception:
        pass


def save_session_state():
    data = {"views": SESSION_VIEWS, "last_user_id": LAST_USER_ID}
    try:
        with open(STATE_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    except Exception:
        pass


def call_one_api(prompt, max_tokens=240, enabled=None):
    if enabled is None:
        enabled = ENABLE_LLM
    if not enabled or not ONE_API_KEY or ONE_API_KEY == "YOUR_ONE_API_KEY":
        return None
    system_prompt = (
        "你是银行养老规划助手。尽可能用最少token输出最终答案，不输出推理过程、JSON或多余解释。"
        "除建议书外，优先用一句话或一个数值回答。"
        "背景假设：当前日期2025-03-31，所有客户当天生日；"
        "未来通胀率年化2%，按月调整；默认投资回报率年化2%，按月复利；"
        "默认预期寿命80岁；退休身份默认干部，并按照现行延迟退休政策退休；"
        "不考虑退休后养老金调整；收益率分布偏度为0。"
    )
    payload = {
        "model": ONE_API_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.1,
        "max_tokens": max_tokens,
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        ONE_API_URL,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {ONE_API_KEY}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"].strip()
    except Exception:
        return None


def rint(x):
    return int(math.floor(float(x) + 0.5))


def yuan(x):
    return f"{rint(x)}元"


def num(x, default=0.0):
    if x is None:
        return default
    return float(x)


CN_NUM = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}


def chinese_to_number(text):
    text = str(text or "").strip()
    if not text:
        return None
    if re.fullmatch(r"\d+(?:\.\d+)?", text):
        return float(text) if "." in text else int(text)
    if "点" in text:
        left, right = text.split("点", 1)
        left_num = chinese_to_number(left) or 0
        digits = []
        for ch in right:
            if ch in CN_NUM:
                digits.append(str(CN_NUM[ch]))
            elif ch.isdigit():
                digits.append(ch)
            else:
                return None
        return float(f"{int(left_num)}.{''.join(digits)}") if digits else float(left_num)
    total = 0
    section = 0
    number = 0
    unit_map = {"十": 10, "百": 100, "千": 1000}
    big_unit_map = {"万": 10000}
    for ch in text:
        if ch in CN_NUM:
            number = CN_NUM[ch]
        elif ch in unit_map:
            unit = unit_map[ch]
            if number == 0:
                number = 1
            section += number * unit
            number = 0
        elif ch in big_unit_map:
            section += number
            if section == 0:
                section = 1
            total += section * big_unit_map[ch]
            section = 0
            number = 0
        else:
            return None
    return total + section + number


def normalize_numeric_text(q):
    q = re.sub(
        r"百分之([零〇一二两三四五六七八九十百千万点\d]+)",
        lambda m: f"{chinese_to_number(m.group(1))}%" if chinese_to_number(m.group(1)) is not None else m.group(0),
        q,
    )
    pattern = r"([零〇一二两三四五六七八九十百千万点]+)(?=(?:年后|年内|岁|元|万元|万|次|天|个月|月|年以上|以下|以上|及以上|及以下))"
    return re.sub(
        pattern,
        lambda m: str(chinese_to_number(m.group(1))) if chinese_to_number(m.group(1)) is not None else m.group(0),
        q,
    )


def extract_user_id(q):
    m = re.search(r"V\d{6}", q, re.I)
    return m.group(0).upper() if m else None


def extract_percent(q, default=None):
    m = re.search(r"(\d+(?:\.\d+)?)\s*%", q)
    if m:
        return float(m.group(1)) / 100
    m = re.search(r"百分之([零〇一二两三四五六七八九十百千万点\d]+)", q)
    if m:
        v = chinese_to_number(m.group(1))
        return float(v) / 100 if v is not None else default
    return default


def extract_year_after(q):
    m = re.search(r"(\d+)\s*年后", q)
    if m:
        return int(m.group(1))
    m = re.search(r"([零〇一二两三四五六七八九十百千万]+)\s*年后", q)
    v = chinese_to_number(m.group(1)) if m else None
    return int(v) if v is not None else None


def extract_age_value(q, default=None):
    m = re.search(r"(\d+)\s*岁", q)
    if m:
        return int(m.group(1))
    m = re.search(r"([零〇一二两三四五六七八九十百千万]+)\s*岁", q)
    v = chinese_to_number(m.group(1)) if m else None
    return int(v) if v is not None else default


def extract_money_value(q, default=None):
    m = re.search(r"(\d+(?:\.\d+)?)\s*(万)?元", q)
    if m:
        v = float(m.group(1))
        if m.group(2):
            v *= 10000
        return v
    m = re.search(r"([零〇一二两三四五六七八九十百千万点]+)\s*(万)?元", q)
    if not m:
        return default
    v = chinese_to_number(m.group(1))
    if v is None:
        return default
    if m.group(2):
        v *= 10000
    return float(v)


def fmt_money_field(x):
    return "无" if rint(num(x)) == 0 else yuan(num(x))


def is_hypothesis(q):
    return any(w in q for w in ("如果", "假如", "假设", "若", "倘若"))


def extract_views(q):
    view = {}
    if is_hypothesis(q):
        return view
    if "消费水平不下降" in q or "维持消费水平" in q:
        view["goal"] = "退休后维持当前消费水平不下降"
    if "最小化风险波动" in q or "风险波动" in q:
        view["allocation"] = "min_risk"
    elif "收益最大化" in q or "投资收益最大化" in q:
        view["allocation"] = "max_return"
    if "税务" in q or "税延" in q:
        view["tax"] = "关注税务规划"
    if "流动性" in q or "灵活申赎" in q or "现金" in q:
        view["liquidity"] = "关注流动性"
    if "长寿" in q or "寿命" in q:
        view["longevity"] = "关注长寿风险"
    if "稳健" in q or "保守" in q or "安全" in q:
        view["style"] = "稳健"
    if "预期寿命" in q or "人均寿命" in q:
        life = extract_age_value(q)
        if life:
            view["life_expectancy"] = life
    if "退休后每月" in q or "退休后月" in q:
        target = extract_money_value(q)
        if target:
            view["target_monthly_expense"] = target
            view["goal"] = f"退休后每月支出{yuan(target)}"
    if ("退休时" in q or "退休前" in q) and ("资产" in q or "攒" in q or "准备" in q):
        target_asset = extract_money_value(q)
        if target_asset:
            view["target_asset"] = target_asset
    return view


def update_session_views(user_id, q):
    global LAST_USER_ID
    if user_id:
        LAST_USER_ID = user_id
    if not user_id or is_hypothesis(q):
        return
    current = SESSION_VIEWS.setdefault(user_id, {})
    current.update(extract_views(q))


def update_session_views_from_plan(user_id, q, plan):
    global LAST_USER_ID
    if user_id:
        LAST_USER_ID = user_id
    if not user_id:
        return
    if plan and plan.get("is_hypothesis") is True:
        return
    views = extract_views(q)
    if isinstance(plan, dict) and isinstance(plan.get("views"), dict):
        for k, v in plan["views"].items():
            if v not in ("", None, [], {}):
                views[k] = v
    if views:
        current = SESSION_VIEWS.setdefault(user_id, {})
        current.update(views)


def merged_views(user_id, q=""):
    views = dict(SESSION_VIEWS.get(user_id, {}))
    views.update(extract_views(q))
    return views


def get_customer(user_id):
    return query_one(
        f"""SELECT User_ID, Age, Gender, Rsk_Cd, Net_Asset, Monthly_Income,
                   Monthly_Expend, Pension, Enterprise_Ann
            FROM {BASE}
            WHERE User_ID=%s""",
        (user_id,),
    )


def risk_num(rsk):
    m = re.search(r"\d", str(rsk or "1"))
    return int(m.group(0)) if m else 1


def product_case():
    return (
        "CASE "
        "WHEN rsk_lvl IN ('R4','R5') AND prod_typ='基金' THEN '权益类产品' "
        "WHEN rsk_lvl='R2' AND prod_typ IN ('基金','理财') THEN '短债类产品' "
        "WHEN rsk_lvl='R3' AND prod_typ IN ('基金','理财') THEN '固收+产品' "
        "WHEN prod_sub_typ='一般性' AND prod_typ='存款' THEN '定期存款' "
        "WHEN prod_sub_typ='现金' THEN '现金理财' "
        "WHEN prod_sub_typ IN ('税延养老年金','养老年金') THEN '年金险' "
        "ELSE '其他' END"
    )


def action_filter_from_question(q):
    if "购买" in q or "买入" in q:
        return "AND action_typ='购买'"
    if "收藏" in q:
        return "AND action_typ='收藏'"
    if "浏览" in q:
        return "AND action_typ IN ('浏览详情','浏览持仓')"
    return ""


def retirement_delay_months(age, gender):
    base_age = 60 if "男" in str(gender) else 55
    birth_year = CURRENT_YEAR - int(age)
    old_retire_year = birth_year + base_age
    months_from_policy = (old_retire_year - 2025) * 12 + (CURRENT_MONTH - 1)
    delay = max(0, math.ceil(months_from_policy / 4))
    return min(36, delay)


def retirement_age_months(age, gender):
    base_age = 60 if "男" in str(gender) else 55
    return base_age * 12 + retirement_delay_months(age, gender)


def months_to_retirement(cus):
    return max(0, retirement_age_months(cus["Age"], cus["Gender"]) - int(cus["Age"]) * 12)


def fmt_year_month(months):
    y, m = divmod(int(months), 12)
    if m == 0:
        return f"{y}年"
    if y == 0:
        return f"{m}个月"
    return f"{y}年{m}个月"


def fmt_age_month(total_months):
    y, m = divmod(int(total_months), 12)
    if m == 0:
        return f"{y}岁"
    return f"{y}岁{m}个月"


def fv_lump(amount, annual_ret, months):
    return amount * (1 + annual_ret / 12) ** months


def fv_annuity(monthly, annual_ret, months):
    r = annual_ret / 12
    if abs(r) < 1e-12:
        return monthly * months
    return monthly * (((1 + r) ** months - 1) / r)


def available_saving(cus, annual_ret=DEFAULT_RETURN):
    months = months_to_retirement(cus)
    surplus = num(cus["Monthly_Income"]) - num(cus["Monthly_Expend"])
    return fv_lump(num(cus["Net_Asset"]), annual_ret, months) + fv_annuity(surplus, annual_ret, months)


def retirement_monthly_expense(cus, pre_inflation=DEFAULT_INFLATION, change_after_years=None, later_inflation=None):
    months = months_to_retirement(cus)
    exp = num(cus["Monthly_Expend"])
    if change_after_years is not None and later_inflation is not None and months > change_after_years * 12:
        first = change_after_years * 12
        second = months - first
        return exp * (1 + pre_inflation / 12) ** first * (1 + later_inflation / 12) ** second
    return exp * (1 + pre_inflation / 12) ** months


def sum_geo(q, n):
    if n <= 0:
        return 0.0
    if abs(q - 1) < 1e-12:
        return float(n)
    return (q ** n - 1) / (q - 1)


def required_saving(
    cus,
    life_expectancy=DEFAULT_LIFE_EXPECTANCY,
    pre_inflation=DEFAULT_INFLATION,
    post_inflation=DEFAULT_INFLATION,
    annual_ret=DEFAULT_RETURN,
    change_after_years=None,
    later_inflation=None,
):
    retire_age_months = retirement_age_months(cus["Age"], cus["Gender"])
    spend_months = max(0, life_expectancy * 12 - retire_age_months)
    exp_raw = retirement_monthly_expense(cus, pre_inflation, change_after_years, later_inflation)
    exp = rint(exp_raw) if change_after_years is None else exp_raw
    living_factor = sum_geo((1 + post_inflation / 12) / (1 + annual_ret / 12), spend_months)
    pension_factor = sum_geo(1 / (1 + post_inflation / 12), spend_months)
    living_need = exp * living_factor
    pension_pv = num(cus["Pension"]) * pension_factor
    enterprise = num(cus.get("Enterprise_Ann"))
    return max(0.0, living_need - pension_pv - enterprise)


def required_breakdown(
    cus,
    life_expectancy=DEFAULT_LIFE_EXPECTANCY,
    pre_inflation=DEFAULT_INFLATION,
    post_inflation=DEFAULT_INFLATION,
    annual_ret=DEFAULT_RETURN,
    change_after_years=None,
    later_inflation=None,
):
    retire_age_months = retirement_age_months(cus["Age"], cus["Gender"])
    spend_months = max(0, life_expectancy * 12 - retire_age_months)
    exp_raw = retirement_monthly_expense(cus, pre_inflation, change_after_years, later_inflation)
    exp = rint(exp_raw) if change_after_years is None else exp_raw
    living_factor = sum_geo((1 + post_inflation / 12) / (1 + annual_ret / 12), spend_months)
    pension_factor = sum_geo(1 / (1 + post_inflation / 12), spend_months)
    living_need = exp * living_factor
    pension_pv = num(cus["Pension"]) * pension_factor
    enterprise = num(cus.get("Enterprise_Ann"))
    gap = max(0.0, living_need - pension_pv - enterprise)
    return living_need, pension_pv, enterprise, gap


def required_saving_with_target_expense(cus, monthly_expense_at_retire, life_expectancy=DEFAULT_LIFE_EXPECTANCY):
    retire_age_m = retirement_age_months(cus["Age"], cus["Gender"])
    spend_months = max(0, life_expectancy * 12 - retire_age_m)
    living_need = monthly_expense_at_retire * sum_geo(1.0, spend_months)
    pension_pv = num(cus["Pension"]) * sum_geo(1 / (1 + DEFAULT_INFLATION / 12), spend_months)
    return max(0.0, living_need - pension_pv - num(cus.get("Enterprise_Ann")))


def customer_features(cus):
    living_need, pension_pv, enterprise, need = required_breakdown(cus)
    avail = available_saving(cus)
    income = num(cus["Monthly_Income"])
    expend = num(cus["Monthly_Expend"])
    surplus = income - expend
    return {
        "surplus": surplus,
        "saving_rate": 0 if income == 0 else surplus / income,
        "expense_income_ratio": 0 if income == 0 else expend / income,
        "asset_cover_months": 0 if expend == 0 else num(cus["Net_Asset"]) / expend,
        "living_need": living_need,
        "pension_pv": pension_pv,
        "enterprise": enterprise,
        "required": need,
        "available": avail,
        "gap": max(0.0, need - avail),
        "gap_rate": 0 if living_need == 0 else need / living_need,
        "coverage_rate": 0 if need == 0 else avail / need,
    }


def extra_monthly_saving_needed(cus):
    need = required_saving(cus)
    current_fv = available_saving(cus)
    shortfall = max(0.0, need - current_fv)
    months = months_to_retirement(cus)
    factor = fv_annuity(1, DEFAULT_RETURN, months)
    return 0.0 if factor <= 0 else shortfall / factor


def min_required_return(cus):
    need = required_saving(cus)
    if available_saving(cus, DEFAULT_RETURN) >= need:
        return DEFAULT_RETURN
    lo, hi = 0.0, 0.30
    for _ in range(60):
        mid = (lo + hi) / 2
        if available_saving(cus, mid) >= need:
            hi = mid
        else:
            lo = mid
    return hi


def preferred_product(user_id, only_purchase=False):
    act_filter = "AND action_typ='购买'" if only_purchase else ""
    return preferred_product_with_filter(user_id, act_filter)


def preferred_product_with_filter(user_id, act_filter=""):
    pc = product_case()
    row = query_one(
        f"""SELECT product, COUNT(*) AS cnt
            FROM (
                SELECT {pc} AS product
                FROM {ACTION}
                WHERE user_id=%s AND prod_typ NOT IN ('非财富') {act_filter}
            ) t
            WHERE product<>'其他'
            GROUP BY product
            ORDER BY cnt DESC, product
            LIMIT 1""",
        (user_id,),
    )
    return row["product"] if row else None


def product_count(user_id, product=None, act_filter=""):
    pc = product_case()
    where_product = "AND product=%s" if product else ""
    params = [user_id]
    if product:
        params.append(product)
    row = query_one(
        f"""SELECT COUNT(*) AS cnt
            FROM (
                SELECT {pc} AS product
                FROM {ACTION}
                WHERE user_id=%s AND prod_typ NOT IN ('非财富') {act_filter}
            ) t
            WHERE product<>'其他' {where_product}""",
        tuple(params),
    )
    return int(row["cnt"]) if row else 0


def product_behavior_count(user_id, product):
    return product_count(user_id, product)


def behavior_summary(user_id):
    pc = product_case()
    pref = preferred_product(user_id) or "现金理财"
    total = product_count(user_id)
    pref_cnt = product_count(user_id, pref)
    last = query_one(
        f"""SELECT action_typ, prod_typ, prod_sub_typ, rsk_lvl, {pc} AS product,
                   DATEDIFF('2025-03-31', DATE(acs_tm)) AS day_gap
            FROM {ACTION}
            WHERE user_id=%s AND prod_typ NOT IN ('非财富')
            ORDER BY acs_tm DESC
            LIMIT 1""",
        (user_id,),
    )
    last_buy = query_one(
        f"""SELECT prod_sub_typ, rsk_lvl, {pc} AS product,
                   DATEDIFF('2025-03-31', DATE(acs_tm)) AS day_gap
            FROM {ACTION}
            WHERE user_id=%s AND action_typ='购买' AND prod_typ NOT IN ('非财富')
            ORDER BY acs_tm DESC
            LIMIT 1""",
        (user_id,),
    )
    return {"pref": pref, "total": total, "pref_cnt": pref_cnt, "last": last, "last_buy": last_buy}


def user_behavior_features(user_id):
    pc = product_case()
    row = query_one(
        f"""SELECT COUNT(*) AS total_cnt,
                   COUNT(DISTINCT DATE(acs_tm)) AS active_days,
                   AVG(HOUR(acs_tm)) AS hour_mean,
                   AVG(CASE WHEN DAYOFWEEK(acs_tm) IN (1,7) THEN 1 ELSE 0 END) AS weekend_ratio
            FROM {ACTION}
            WHERE user_id=%s""",
        (user_id,),
    ) or {}
    recent = query_one(
        f"""SELECT action_typ, prod_typ, prod_sub_typ, rsk_lvl, {pc} AS product,
                   DATEDIFF('2025-03-31', DATE(acs_tm)) AS day_gap
            FROM {ACTION}
            WHERE user_id=%s AND prod_typ NOT IN ('非财富')
            ORDER BY acs_tm DESC
            LIMIT 1""",
        (user_id,),
    ) or {}
    last5 = query_one(
        f"""SELECT
                   SUM(action_typ='浏览详情' OR action_typ='浏览持仓') AS view_cnt,
                   SUM(action_typ='收藏') AS fav_cnt,
                   SUM(action_typ='购买') AS buy_cnt,
                   COUNT(DISTINCT prod_sub_typ) AS unique_sub_cnt,
                   AVG(CAST(REPLACE(rsk_lvl,'R','') AS UNSIGNED)) AS rsk_mean,
                   MAX(CAST(REPLACE(rsk_lvl,'R','') AS UNSIGNED)) AS rsk_max,
                   MIN(CAST(REPLACE(rsk_lvl,'R','') AS UNSIGNED)) AS rsk_min
            FROM (
                SELECT action_typ, prod_sub_typ, rsk_lvl
                FROM {ACTION}
                WHERE user_id=%s AND prod_typ NOT IN ('非财富')
                ORDER BY acs_tm DESC
                LIMIT 5
            ) t""",
        (user_id,),
    ) or {}
    pref = preferred_product(user_id) or "现金理财"
    return {
        "total_cnt": int(row.get("total_cnt") or 0),
        "active_days": int(row.get("active_days") or 0),
        "hour_mean": num(row.get("hour_mean")),
        "weekend_ratio": num(row.get("weekend_ratio")),
        "last": recent,
        "last5": last5,
        "pref": pref,
        "pref_cnt": product_count(user_id, pref),
    }


def product_scenario_features(cus):
    need = required_saving(cus)
    rows = []
    for p in allowed_products(cus):
        fv = available_saving(cus, p["ret_mid"])
        rows.append({
            "name": p["name"],
            "risk": p["risk"],
            "ret": p["ret_mid"],
            "ret_min": p["ret_min"],
            "ret_mid": p["ret_mid"],
            "ret_max": p["ret_max"],
            "fv": fv,
            "fv_min": available_saving(cus, p["ret_min"]),
            "fv_max": available_saving(cus, p["ret_max"]),
            "can_cover": fv >= need,
            "cover_ratio": 0 if need <= 0 else fv / need,
            "term": p["term"],
            "use_case": p["use_case"],
        })
    return rows


def fmt_rate(x):
    s = f"{x * 100:.2f}".rstrip("0").rstrip(".")
    return f"{s}%"


def fmt_rate_range(lo, hi):
    if abs(lo - hi) < 1e-12:
        return fmt_rate(lo)
    return f"{fmt_rate(lo)}-{fmt_rate(hi)}"


def product_scenario_text(cus):
    rows = product_scenario_features(cus)
    parts = []
    for r in rows:
        if abs(r["ret_min"] - r["ret_max"]) < 1e-12:
            parts.append(f"{r['name']}年化{fmt_rate(r['ret_mid'])}可积累{yuan(r['fv'])}，期限{r['term']}")
        else:
            parts.append(f"{r['name']}年化{fmt_rate_range(r['ret_min'], r['ret_max'])}可积累{yuan(r['fv_min'])}-{yuan(r['fv_max'])}，期限{r['term']}")
    return "；".join(parts)


def product_by_name(name):
    normalized = normalize_product_name(name)
    if not normalized:
        return None
    for p in PRODUCTS:
        if p["name"] == normalized:
            return p
    return None


def product_rate_by_mode(p, mode="mid"):
    mode = str(mode or "mid").lower()
    if mode in ("min", "low", "pessimistic", "悲观", "最低"):
        return p["ret_min"]
    if mode in ("max", "high", "optimistic", "乐观", "最高"):
        return p["ret_max"]
    return p["ret_mid"]


def answer_product_projection(cus, params):
    p = product_by_name(params.get("product_name") or params.get("product"))
    if not p:
        return None
    months = params.get("months")
    years = params.get("years")
    mode = params.get("return_scenario") or params.get("scenario") or "mid"
    try:
        months = int(months) if months not in ("", None) else None
    except Exception:
        months = None
    try:
        years = float(years) if years not in ("", None) else None
    except Exception:
        years = None
    if months is None:
        months = int(years * 12) if years is not None else months_to_retirement(cus)
    amount = params.get("amount")
    monthly = params.get("monthly_amount")
    try:
        amount = float(amount) if amount not in ("", None) else num(cus["Net_Asset"])
    except Exception:
        amount = num(cus["Net_Asset"])
    try:
        monthly = float(monthly) if monthly not in ("", None) else num(cus["Monthly_Income"]) - num(cus["Monthly_Expend"])
    except Exception:
        monthly = num(cus["Monthly_Income"]) - num(cus["Monthly_Expend"])
    if mode in ("range", "区间", "范围"):
        low = fv_lump(amount, p["ret_min"], months) + fv_annuity(monthly, p["ret_min"], months)
        high = fv_lump(amount, p["ret_max"], months) + fv_annuity(monthly, p["ret_max"], months)
        return f"{p['name']}按年化{fmt_rate_range(p['ret_min'], p['ret_max'])}测算，{fmt_year_month(months)}后可积累{yuan(low)}-{yuan(high)}"
    ret = product_rate_by_mode(p, mode)
    fv = fv_lump(amount, ret, months) + fv_annuity(monthly, ret, months)
    return f"{p['name']}按年化{fmt_rate(ret)}测算，{fmt_year_month(months)}后可积累{yuan(fv)}"


def answer_gap_range_by_product(cus, params):
    p = product_by_name(params.get("product_name") or params.get("product"))
    if not p:
        return product_scenario_text(cus)
    need = required_saving(cus)
    low = available_saving(cus, p["ret_min"])
    mid = available_saving(cus, p["ret_mid"])
    high = available_saving(cus, p["ret_max"])
    gap_low = max(0.0, need - high)
    gap_high = max(0.0, need - low)
    if abs(p["ret_min"] - p["ret_max"]) < 1e-12:
        return f"{p['name']}年化{fmt_rate(p['ret_mid'])}，退休时可积累{yuan(mid)}，最低需积攒{yuan(need)}，缺口{yuan(max(0.0, need - mid))}"
    return f"{p['name']}年化{fmt_rate_range(p['ret_min'], p['ret_max'])}，退休时可积累{yuan(low)}-{yuan(high)}，最低需积攒{yuan(need)}，缺口范围{yuan(gap_low)}-{yuan(gap_high)}"


def answer_ranked_product_query(cus, params):
    metric = str(params.get("rank_metric") or params.get("metric") or "")
    direction = str(params.get("rank_direction") or params.get("direction") or "")
    metric_l = metric.lower()
    direction_l = direction.lower()
    products = allowed_products(cus)
    if not products:
        return None
    need = required_saving(cus)
    rows = []
    for p in products:
        fv_mid = available_saving(cus, p["ret_mid"])
        gap_mid = max(0.0, need - fv_mid)
        rows.append({
            "product": p,
            "return": p["ret_mid"],
            "risk": p["risk"],
            "gap": gap_mid,
            "coverage": 0 if need <= 0 else fv_mid / need,
            "fv": fv_mid,
        })
    if metric_l in ("return", "收益", "收益率", "年化", "ret"):
        reverse = direction_l not in ("min", "最低", "low")
        best = sorted(rows, key=lambda r: (r["return"], -r["risk"]), reverse=reverse)[0]
        p = best["product"]
        return f"{p['name']}，年化{fmt_rate_range(p['ret_min'], p['ret_max'])}"
    if metric_l in ("risk", "风险", "风险等级", "波动"):
        reverse = direction_l in ("max", "最高", "high")
        best = sorted(rows, key=lambda r: (r["risk"], -r["return"]), reverse=reverse)[0]
        p = best["product"]
        return f"{p['name']}，风险等级R{p['risk']}，年化{fmt_rate_range(p['ret_min'], p['ret_max'])}"
    if metric_l in ("gap", "缺口", "资金缺口", "养老金缺口"):
        reverse = direction_l in ("max", "最高", "high")
        best = sorted(rows, key=lambda r: (r["gap"], -r["coverage"]), reverse=reverse)[0]
        p = best["product"]
        return f"{p['name']}，退休时可积累{yuan(best['fv'])}，缺口{yuan(best['gap'])}"
    if metric_l in ("coverage", "覆盖率", "覆盖", "达成率"):
        reverse = direction_l not in ("min", "最低", "low")
        best = sorted(rows, key=lambda r: (r["coverage"], r["return"]), reverse=reverse)[0]
        p = best["product"]
        return f"{p['name']}，覆盖率{rint(best['coverage'] * 100)}%，退休时可积累{yuan(best['fv'])}"
    if metric_l in ("term", "期限", "投资期限"):
        flexible = [r for r in rows if "灵活" in r["product"]["term"]]
        if flexible and direction_l in ("min", "最低", "短", "short"):
            p = sorted(flexible, key=lambda r: (-r["return"], r["risk"]))[0]["product"]
            return f"{p['name']}，投资期限{p['term']}"
    return None


def normalize_product_name(name):
    name = str(name or "")
    for p in PRODUCTS:
        if p["name"] in name or name in p["name"]:
            return p["name"]
    if "现金" in name:
        return "现金理财"
    if "定期" in name or "存款" in name:
        return "定期存款"
    if "短债" in name:
        return "短债类产品"
    if "固收" in name:
        return "固收+产品"
    if "权益" in name or "基金" in name or "股票" in name:
        return "权益类产品"
    if "年金" in name:
        return "年金险"
    return None


def normalize_action_filter(action_name):
    action_name = str(action_name or "")
    if "购买" in action_name or "买入" in action_name:
        return "AND action_typ='购买'"
    if "收藏" in action_name:
        return "AND action_typ='收藏'"
    if "持仓" in action_name:
        return "AND action_typ='浏览持仓'"
    if "浏览" in action_name:
        return "AND action_typ IN ('浏览详情','浏览持仓')"
    if "赎回" in action_name:
        return "AND action_typ='赎回'"
    return ""


def answer_product_action_query(plan, user_id=None):
    params = plan.get("params", {}) if isinstance(plan, dict) else {}
    product = normalize_product_name(params.get("product_name") or params.get("product"))
    action_filter = normalize_action_filter(params.get("action_type") or params.get("action"))
    if user_id and product:
        return f"{product_count(user_id, product, action_filter)}次"
    if user_id and not product:
        return f"{product_count(user_id, None, action_filter)}次"
    if not product:
        return None
    pc = product_case()
    row = query_one(
        f"""SELECT COUNT(DISTINCT user_id) AS cnt
            FROM (
                SELECT user_id, {pc} AS product
                FROM {ACTION}
                WHERE prod_typ NOT IN ('非财富') {action_filter}
            ) t
            WHERE product=%s""",
        (product,),
    )
    return f"{int(row['cnt'])}个" if row else None


def answer_param_required_saving(cus, params):
    life = params.get("life_expectancy")
    ret = params.get("return_rate")
    inf = params.get("inflation_rate")
    yrs = params.get("change_after_years")
    target = params.get("target_monthly_expense")
    try:
        life = int(life) if life not in ("", None) else DEFAULT_LIFE_EXPECTANCY
    except Exception:
        life = DEFAULT_LIFE_EXPECTANCY
    try:
        ret = float(ret) if ret not in ("", None) else DEFAULT_RETURN
    except Exception:
        ret = DEFAULT_RETURN
    try:
        inf = float(inf) if inf not in ("", None) else DEFAULT_INFLATION
    except Exception:
        inf = DEFAULT_INFLATION
    try:
        yrs = int(yrs) if yrs not in ("", None) else None
    except Exception:
        yrs = None
    try:
        target = float(target) if target not in ("", None) else None
    except Exception:
        target = None
    if target:
        return yuan(required_saving_with_target_expense(cus, target, life))
    if yrs is not None and inf is not None:
        return yuan(required_saving(cus, life_expectancy=life, pre_inflation=DEFAULT_INFLATION, post_inflation=inf, annual_ret=ret, change_after_years=yrs, later_inflation=inf))
    return yuan(required_saving(cus, life_expectancy=life, post_inflation=inf, annual_ret=ret))


def scored_purchase_product(user_id):
    pc = product_case()
    row = query_one(
        f"""SELECT product, SUM(score) AS score
            FROM (
                SELECT {pc} AS product,
                       (CASE action_typ
                            WHEN '购买' THEN 8
                            WHEN '收藏' THEN 5
                            WHEN '浏览持仓' THEN 3
                            WHEN '浏览详情' THEN 2
                            ELSE 1 END)
                       * (1 + CASE
                            WHEN DATEDIFF('2025-03-31', DATE(acs_tm)) <= 1 THEN 1.0
                            WHEN DATEDIFF('2025-03-31', DATE(acs_tm)) <= 3 THEN 0.6
                            WHEN DATEDIFF('2025-03-31', DATE(acs_tm)) <= 7 THEN 0.3
                            ELSE 0 END) AS score
                FROM {ACTION}
                WHERE user_id=%s AND prod_typ NOT IN ('非财富')
            ) t
            WHERE product<>'其他'
            GROUP BY product
            ORDER BY score DESC, product
            LIMIT 1""",
        (user_id,),
    )
    return row["product"] if row else None


def allowed_products(cus):
    rn = risk_num(cus["Rsk_Cd"])
    return [p for p in PRODUCTS if p["risk"] <= rn]


def max_return_product(cus):
    return max(allowed_products(cus), key=lambda p: (p["ret"], -p["risk"]))


def min_risk_allocation(cus):
    need = required_saving(cus)
    candidates = []
    for p in allowed_products(cus):
        fv = available_saving(cus, p["ret"])
        if fv >= need:
            candidates.append((p["risk"], p["ret"], p, fv))
    if not candidates:
        p = max_return_product(cus)
        return f"{p['name']}配置100%"
    _, _, main, full_fv = sorted(candidates, key=lambda x: (x[0], x[1]))[0]
    main_pct = int(math.ceil(need / full_fv * 100 - 1e-12))
    rest = max(0, 100 - main_pct)
    cash = min(10, rest)
    annuity = rest - cash
    parts = [f"{main['name']}配置{main_pct}%"]
    if cash:
        parts.append(f"现金理财{cash}%")
    if annuity:
        parts.append(f"年金险{annuity}%")
    return "；".join(parts)


def stage_preference_allocation(user_id, cus):
    need = required_saving(cus)
    age = int(cus["Age"])
    rn = risk_num(cus["Rsk_Cd"])
    pref = preferred_product(user_id) or "现金理财"
    if rn <= 2:
        main = "短债类产品" if rn >= 2 else "定期存款"
    elif age < 45:
        main = "固收+产品"
    elif age < 55:
        main = "固收+产品"
    else:
        main = "短债类产品" if rn >= 2 else "定期存款"
    product_ret = {p["name"]: p["ret"] for p in allowed_products(cus)}
    if main not in product_ret:
        main = max_return_product(cus)["name"]
    full_fv = available_saving(cus, product_ret[main])
    main_pct = 100 if full_fv <= 0 else min(100, max(50, int(math.ceil(need / full_fv * 100 - 1e-12))))
    cash_pct = 10
    ann_pct = max(0, 100 - main_pct - cash_pct)
    if pref == "现金理财" and cash_pct < 20 and main_pct <= 80:
        cash_pct = 20
        ann_pct = max(0, 100 - main_pct - cash_pct)
    if ann_pct == 0 and main_pct <= 85:
        ann_pct = 5
        cash_pct = max(0, 100 - main_pct - ann_pct)
    parts = [f"{main}配置{main_pct}%"]
    if cash_pct:
        parts.append(f"现金理财{cash_pct}%")
    if ann_pct:
        parts.append(f"年金险{ann_pct}%")
    return "；".join(parts)


def answer_aggregate(q):
    if ("男" in q or "女" in q) and ("多少客户" in q or "有多少" in q or "几个" in q):
        gender = "男" if "男" in q else "女"
        cnt = scalar(f"SELECT COUNT(*) AS cnt FROM {BASE} WHERE Gender=%s", (gender,))
        return f"{int(cnt)}个"

    if ("企业年金" in q and ("不为0" in q or "非零" in q or "有企业年金" in q)) and ("多少" in q or "几个" in q):
        cnt = scalar(f"SELECT COUNT(*) AS cnt FROM {BASE} WHERE Enterprise_Ann>0")
        return f"{int(cnt)}个"

    if "平均年龄" in q and "权益类产品" in q:
        m = re.search(r"(\d+)\s*次", q)
        min_cnt = int(m.group(1)) if m else 2
        row = query_one(
            f"""WITH T AS (
                    SELECT user_id, COUNT(*) AS view_cnt
                    FROM {ACTION}
                    WHERE action_typ IN ('浏览详情','浏览持仓')
                      AND prod_typ='基金'
                      AND rsk_lvl IN ('R4','R5')
                    GROUP BY user_id
                    HAVING view_cnt >= %s
                )
                SELECT AVG(b.Age) AS avg_age
                FROM T INNER JOIN {BASE} b ON b.User_ID=T.user_id""",
            (min_cnt,),
        )
        return f"{rint(num(row['avg_age']))}岁"

    if "年龄" in q and ("多少客户" in q or "有多少" in q):
        m = re.search(r"年龄在\s*(\d+)\s*岁?(及以上|以上|及以下|以下)?", q)
        if not m:
            m = re.search(r"(\d+)\s*岁?(及以上|以上|及以下|以下)", q)
        if not m:
            m = re.search(r"(大于等于|不低于|至少|超过|小于等于|不超过|低于)\s*(\d+)\s*岁?", q)
            if m:
                word, age_text = m.group(1), m.group(2)
                age = int(age_text)
                if word in ("大于等于", "不低于", "至少"):
                    op = ">="
                elif word == "超过":
                    op = ">"
                elif word in ("小于等于", "不超过"):
                    op = "<="
                else:
                    op = "<"
                cnt = scalar(f"SELECT COUNT(*) AS cnt FROM {BASE} WHERE Age {op} %s", (age,))
                return f"{int(cnt)}个"
        if m:
            age = int(m.group(1))
            word = m.group(2) or "及以上"
            if "以下" in word:
                op = "<=" if "及" in word else "<"
            else:
                op = ">=" if "及" in word else ">"
            cnt = scalar(f"SELECT COUNT(*) AS cnt FROM {BASE} WHERE Age {op} %s", (age,))
            return f"{int(cnt)}个"

    m = re.search(r"(R[1-5])\s*(风险)?客户.*(多少|几)", q, re.I)
    if m:
        rsk = m.group(1).upper()
        cnt = scalar(f"SELECT COUNT(*) AS cnt FROM {BASE} WHERE Rsk_Cd=%s", (rsk,))
        return f"{int(cnt)}个"

    metric_map = [
        (("净资产", "资产"), "Net_Asset", "元"),
        (("月收入", "收入"), "Monthly_Income", "元"),
        (("月支出", "支出"), "Monthly_Expend", "元"),
        (("退休金", "养老金"), "Pension", "元"),
        (("企业年金",), "Enterprise_Ann", "元"),
    ]
    for keys, col, unit in metric_map:
        if any(k in q for k in keys):
            if "最高" in q or "最多" in q:
                row = query_one(f"SELECT User_ID, {col} AS v FROM {BASE} ORDER BY {col} DESC LIMIT 1")
                return f"{row['User_ID']}，{yuan(num(row['v']))}"
            if "最低" in q or "最少" in q:
                row = query_one(f"SELECT User_ID, {col} AS v FROM {BASE} ORDER BY {col} ASC LIMIT 1")
                return f"{row['User_ID']}，{yuan(num(row['v']))}"
            if "平均" in q:
                v = scalar(f"SELECT AVG({col}) AS v FROM {BASE}")
                return yuan(num(v)) if unit == "元" else str(v)
            m = re.search(r"(超过|大于|高于|不低于|至少|大于等于|低于|小于|不超过|小于等于)\s*(\d+(?:\.\d+)?)", q)
            if ("多少客户" in q or "有多少" in q or "几个" in q) and m:
                word, val = m.group(1), float(m.group(2))
                if word in ("超过", "大于", "高于"):
                    op = ">"
                elif word in ("不低于", "至少", "大于等于"):
                    op = ">="
                elif word in ("不超过", "小于等于"):
                    op = "<="
                else:
                    op = "<"
                cnt = scalar(f"SELECT COUNT(*) AS cnt FROM {BASE} WHERE {col} {op} %s", (val,))
                return f"{int(cnt)}个"

    if "月结余" in q or "每月结余" in q or "结余" in q:
        expr = "(Monthly_Income-Monthly_Expend)"
        if "平均" in q:
            v = scalar(f"SELECT AVG({expr}) AS v FROM {BASE}")
            return yuan(num(v))
        m = re.search(r"(超过|大于|高于|不低于|至少|大于等于|低于|小于|不超过|小于等于)\s*(\d+(?:\.\d+)?)", q)
        if ("多少客户" in q or "有多少" in q or "几个" in q) and m:
            word, val = m.group(1), float(m.group(2))
            if word in ("超过", "大于", "高于"):
                op = ">"
            elif word in ("不低于", "至少", "大于等于"):
                op = ">="
            elif word in ("不超过", "小于等于"):
                op = "<="
            else:
                op = "<"
            cnt = scalar(f"SELECT COUNT(*) AS cnt FROM {BASE} WHERE {expr} {op} %s", (val,))
            return f"{int(cnt)}个"
    return None


def answer_plan_aggregate(plan):
    params = plan.get("params", {}) if isinstance(plan, dict) else {}
    metric_map = {
        "age": ("Age", "岁"),
        "年龄": ("Age", "岁"),
        "net_asset": ("Net_Asset", "元"),
        "净资产": ("Net_Asset", "元"),
        "asset": ("Net_Asset", "元"),
        "monthly_income": ("Monthly_Income", "元"),
        "月收入": ("Monthly_Income", "元"),
        "income": ("Monthly_Income", "元"),
        "monthly_expend": ("Monthly_Expend", "元"),
        "月支出": ("Monthly_Expend", "元"),
        "pension": ("Pension", "元"),
        "养老金": ("Pension", "元"),
        "enterprise_ann": ("Enterprise_Ann", "元"),
        "企业年金": ("Enterprise_Ann", "元"),
        "surplus": ("(Monthly_Income-Monthly_Expend)", "元"),
        "月结余": ("(Monthly_Income-Monthly_Expend)", "元"),
    }
    agg = str(params.get("aggregate") or params.get("aggregate_type") or "").lower()
    metric = str(params.get("metric") or params.get("metric_name") or "")
    col_unit = metric_map.get(metric)
    if not col_unit or agg not in ("avg", "average", "mean", "max", "min", "count"):
        return None
    col, unit = col_unit
    wheres = []
    sql_params = []
    gender = params.get("gender")
    if gender in ("男", "女"):
        wheres.append("Gender=%s")
        sql_params.append(gender)
    rsk = params.get("risk") or params.get("rsk_cd")
    if isinstance(rsk, str) and re.fullmatch(r"R[1-5]", rsk, re.I):
        wheres.append("Rsk_Cd=%s")
        sql_params.append(rsk.upper())
    op_map = {"gt": ">", "gte": ">=", "ge": ">=", "lt": "<", "lte": "<=", "le": "<=", ">": ">", ">=": ">=", "<": "<", "<=": "<="}
    cond_metric = str(params.get("condition_metric") or "")
    cond_col_unit = metric_map.get(cond_metric)
    op = op_map.get(str(params.get("comparison_op") or params.get("op") or "").lower())
    val = params.get("threshold")
    if cond_col_unit and op and val is not None:
        try:
            val = float(val)
            wheres.append(f"{cond_col_unit[0]} {op} %s")
            sql_params.append(val)
        except Exception:
            pass
    where_sql = (" WHERE " + " AND ".join(wheres)) if wheres else ""
    if agg == "count":
        v = scalar(f"SELECT COUNT(*) AS v FROM {BASE}{where_sql}", tuple(sql_params))
        return f"{int(v)}个"
    if agg in ("avg", "average", "mean"):
        v = scalar(f"SELECT AVG({col}) AS v FROM {BASE}{where_sql}", tuple(sql_params))
        return yuan(num(v)) if unit == "元" else f"{rint(num(v))}{unit}"
    order = "DESC" if agg == "max" else "ASC"
    row = query_one(f"SELECT User_ID, {col} AS v FROM {BASE}{where_sql} ORDER BY {col} {order} LIMIT 1", tuple(sql_params))
    if not row:
        return None
    return f"{row['User_ID']}，{yuan(num(row['v'])) if unit == '元' else str(rint(num(row['v']))) + unit}"


def answer_field(q, cus):
    if ("年龄" in q or "多大" in q) and "多少客户" not in q and "平均年龄" not in q:
        return f"{int(cus['Age'])}岁"
    if "结余" in q:
        return yuan(num(cus["Monthly_Income"]) - num(cus["Monthly_Expend"]))

    fields = [
        ("风险评级", "Rsk_Cd", ""),
        ("风险等级", "Rsk_Cd", ""),
        ("风险承受能力", "Rsk_Cd", ""),
        ("风险", "Rsk_Cd", ""),
        ("净资产", "Net_Asset", "元"),
        ("资产", "Net_Asset", "元"),
        ("月收入", "Monthly_Income", "元"),
        ("每月收入", "Monthly_Income", "元"),
        ("收入", "Monthly_Income", "元"),
        ("月支出", "Monthly_Expend", "元"),
        ("每月支出", "Monthly_Expend", "元"),
        ("支出", "Monthly_Expend", "元"),
        ("退休金", "Pension", "元"),
        ("养老金", "Pension", "元"),
        ("社保", "Pension", "元"),
        ("企业年金", "Enterprise_Ann", "元"),
        ("性别", "Gender", ""),
    ]
    for key, col, unit in fields:
        if key in q:
            val = cus[col]
            return yuan(num(val)) if unit == "元" else str(val)
    return None


def answer_goal_adjustment(cus):
    need = required_saving(cus)
    base_fv = available_saving(cus, DEFAULT_RETURN)
    detailed = False
    if base_fv >= need:
        return "能达成目标"
    for p in sorted(allowed_products(cus), key=lambda x: (x["ret"], x["risk"])):
        if p["name"] == "定期存款":
            continue
        if available_saving(cus, p["ret"]) >= need:
            return f"不能，需要改为投资{p['name']}"
    p = max_return_product(cus)
    return f"不能，建议提高每月结余并配置{p['name']}"


def answer_goal_adjustment_detail(cus):
    need = required_saving(cus)
    base_fv = available_saving(cus, DEFAULT_RETURN)
    if base_fv >= need:
        return f"能达成目标。按定期存款2%测算，退休时可积累{yuan(base_fv)}，高于最低需积攒{yuan(need)}。"
    gap = need - base_fv
    for p in sorted(allowed_products(cus), key=lambda x: (x["ret"], x["risk"])):
        if p["name"] == "定期存款":
            continue
        fv = available_saving(cus, p["ret"])
        if fv >= need:
            return f"不能。按定期存款2%测算，退休时可积累{yuan(base_fv)}，低于最低需积攒{yuan(need)}，缺口{yuan(gap)}；在{cus['Rsk_Cd']}风险范围内，{p['name']}可覆盖缺口，建议改为投资{p['name']}。"
    p = max_return_product(cus)
    return f"不能。按定期存款2%测算缺口{yuan(gap)}，建议提高每月结余并配置{p['name']}。"


def customer_stage(cus):
    age = int(cus["Age"])
    if age < 35:
        return "积累期"
    if age < 50:
        return "成长期"
    if months_to_retirement(cus) > 0:
        return "临近退休期"
    return "退休期"


def answer_kyc(user_id, cus):
    f = customer_features(cus)
    return (
        f"客户{user_id}：{int(cus['Age'])}岁，{cus['Gender']}，{customer_stage(cus)}，风险评级{cus['Rsk_Cd']}；"
        f"净资产{yuan(num(cus['Net_Asset']))}，月收入{yuan(num(cus['Monthly_Income']))}，月支出{yuan(num(cus['Monthly_Expend']))}，"
        f"月结余{yuan(f['surplus'])}，储蓄率{rint(f['saving_rate']*100)}%，支出收入比{rint(f['expense_income_ratio']*100)}%，资产可覆盖约{rint(f['asset_cover_months'])}个月支出；"
        f"养老金{yuan(num(cus['Pension']))}/月，企业年金{fmt_money_field(cus.get('Enterprise_Ann'))}。"
    )


def answer_readiness(cus):
    f = customer_features(cus)
    if f["available"] >= f["required"]:
        return f"养老准备基本充分，退休时可积累{yuan(f['available'])}，高于养老金缺口{yuan(f['required'])}，覆盖率{rint(f['coverage_rate']*100)}%。"
    return f"养老准备不足，退休时可积累{yuan(f['available'])}，养老金缺口{yuan(f['required'])}，仍差{yuan(f['gap'])}，覆盖率{rint(f['coverage_rate']*100)}%。"


def answer_risk_analysis(cus):
    need = required_saving(cus)
    avail = available_saving(cus)
    risks = []
    if avail < need:
        risks.append("养老金缺口风险")
    if num(cus["Monthly_Income"]) <= num(cus["Monthly_Expend"]):
        risks.append("收支不平衡风险")
    if risk_num(cus["Rsk_Cd"]) <= 2:
        risks.append("长期收益不足风险")
    risks.extend(["通胀风险", "长寿风险"])
    return "主要风险：" + "、".join(dict.fromkeys(risks)) + "。"


def answer_report(user_id, cus, q=""):
    views = merged_views(user_id, q)
    life_expectancy = int(views.get("life_expectancy", DEFAULT_LIFE_EXPECTANCY))
    retire_months = months_to_retirement(cus)
    retire_age = fmt_age_month(retirement_age_months(cus["Age"], cus["Gender"]))
    retire_exp = views.get("target_monthly_expense") or retirement_monthly_expense(cus)
    if views.get("target_monthly_expense"):
        need = required_saving_with_target_expense(cus, retire_exp, life_expectancy)
        retire_age_m = retirement_age_months(cus["Age"], cus["Gender"])
        spend_months = max(0, life_expectancy * 12 - retire_age_m)
        living_need = retire_exp * spend_months
        pension_pv = num(cus["Pension"]) * sum_geo(1 / (1 + DEFAULT_INFLATION / 12), spend_months)
        enterprise = num(cus.get("Enterprise_Ann"))
    else:
        living_need, pension_pv, enterprise, need = required_breakdown(cus, life_expectancy=life_expectancy)
    avail = available_saving(cus)
    gap = max(0.0, need - avail)
    feats = customer_features(cus)
    bs = behavior_summary(user_id)
    pref = bs["pref"]
    pref_cnt = bs["pref_cnt"]
    pref_ratio = 0 if bs["total"] == 0 else pref_cnt / bs["total"] * 100
    alloc = max_return_product(cus)["name"] + "配置100%" if views.get("allocation") == "max_return" else min_risk_allocation(cus)
    goal = views.get("goal", "退休后维持当前消费水平不下降")
    concerns = []
    for k in ("liquidity", "tax", "longevity", "style"):
        if views.get(k):
            concerns.append(views[k])
    if views.get("allocation") == "max_return":
        concerns.append("追求收益最大化")
    elif views.get("allocation") == "min_risk":
        concerns.append("最小化风险波动")
    concern_text = "；".join(dict.fromkeys(concerns)) if concerns else "消费水平不下降、风险可控、定期检视"
    readiness = "可覆盖" if avail >= need else f"仍有{yuan(gap)}缺口"
    if views.get("allocation") == "max_return":
        alloc_title = "客户偏好收益最大化方案"
    elif views.get("allocation") == "min_risk":
        alloc_title = "客户偏好最小化风险波动方案"
    else:
        alloc_title = "资产配置建议"
    return (
        f"1.基本情况：客户{user_id}，{int(cus['Age'])}岁，{cus['Gender']}，{customer_stage(cus)}，风险评级{cus['Rsk_Cd']}；"
        f"净资产{yuan(num(cus['Net_Asset']))}，月收入{yuan(num(cus['Monthly_Income']))}，月支出{yuan(num(cus['Monthly_Expend']))}，月结余{yuan(feats['surplus'])}，养老金{yuan(num(cus['Pension']))}/月，企业年金{fmt_money_field(cus.get('Enterprise_Ann'))}。\n"
        f"2.基本假设：预期寿命{life_expectancy}岁，长期通胀率2%，默认投资回报率2%，退休年龄{retire_age}，距退休{fmt_year_month(retire_months)}。\n"
        f"3.养老目标：{goal}，退休时每月支出约{yuan(retire_exp)}；关注点为{concern_text}。\n"
        f"4.退休后财富需求测算：退休后总需求{yuan(living_need)}，养老金现值{yuan(pension_pv)}，企业年金{yuan(enterprise)}，最低需积攒{yuan(need)}；默认可积累{yuan(avail)}，{readiness}，覆盖率{rint(feats['coverage_rate']*100)}%。\n"
        f"5.产品偏好：根据行为记录，客户偏好{pref}{f'，相关行为{pref_cnt}次，占比{rint(pref_ratio)}%' if pref_cnt else ''}。\n"
        f"6.资产配置方式与具体方案：{alloc_title}：{alloc}。现金理财用于收支平衡和流动性，年金险对冲长寿风险，固收+/短债承接稳健长期投资；如适用，关注税延养老年金。\n"
        f"7.其他建议：每年至少检视一次收入支出、风险评级、通胀和养老目标，偏离目标时调整结余率或配置比例；综合结论是当前方案以覆盖养老金缺口为核心，兼顾风险预防、税务规划和长期复利。"
    )


def parse_json_obj(text):
    if not text:
        return {}
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def llm_question_plan(q):
    prompt = (
        "你是养老规划Agent的路由器，只做意图、参数和记忆抽取，不回答问题。返回严格JSON，不要解释。\n"
        "可选intent：report,kyc,readiness,risk_analysis,max_return_alloc,min_risk_alloc,"
        "goal_adjustment,goal_adjustment_detail,longevity_product,behavior_preference,"
        "future_purchase,retirement_age,months_to_retirement,retire_expense,required_saving,"
        "available_saving,living_need,pension_pv,extra_monthly_saving,min_required_return,"
        "aggregate_query,behavior_features,product_scenarios,stage_preference_alloc,"
        "product_action_query,param_required_saving,product_projection,gap_range_by_product,"
        "ranked_product_query,unknown。\n"
        "所有固定数值、SQL查询、收益测算、产品配置都交给Python函数执行。你只决定调用哪个函数和传什么参数。\n"
        "params可包含：life_expectancy, change_after_years, inflation_rate, return_rate, target_monthly_expense, product_name, years, months, amount, monthly_amount, return_scenario。百分比用小数，如3%为0.03。\n"
        "views用于跨题记忆：goal, allocation(max_return/min_risk), tax, liquidity, longevity, style, life_expectancy, target_monthly_expense。"
        "如问题含如果、假如、假设、若、倘若，则is_hypothesis=true，views不应影响后续建议书；"
        "如问题含认为、想要、希望、预期、关注且不是假设，则is_hypothesis=false，相关views应记录。\n"
        "Q9训练：全部投资定期存款能否达成/如何调整=>goal_adjustment；要求解释/测算过程=>goal_adjustment_detail。\n"
        "Q10训练：未来一个星期/未来一周/未来7天/下周最可能购买=>future_purchase。\n"
        "Q10特征思考：预测购买时应使用近期行为、购买/收藏/浏览权重、最近7天活跃、历史偏好、产品风险延续等特征。\n"
        "Q11训练：寿命延长到90岁、长寿风险、终身现金流、增加配置=>longevity_product。\n"
        "Q12训练：如果想要收益最大化=>max_return_alloc且is_hypothesis=true，不写入views。\n"
        "Q13训练：想要在满足养老需求基础上最小化风险波动=>min_risk_alloc，views.allocation='min_risk'。"
        "如问题强调人生阶段、年龄、风险等级、行为偏好综合配置=>stage_preference_alloc。\n"
        "Q14训练：N年后通胀率提升/上升/变为X%并维持=>required_saving，params给change_after_years和inflation_rate。\n"
        "Q15训练：生成养老规划建议书=>report，建议书必须汇总历史views并包含7章。\n"
        "聚合查询训练：全体客户平均/最高/最低/数量=>aggregate_query，params给aggregate、metric、condition_metric、comparison_op、threshold、gender、risk。"
        "如问客户行为特征/活跃特征/最近行为=>behavior_features；问各产品情景测算/能否覆盖=>product_scenarios。\n"
        "产品行为统计训练：问某客户某产品浏览/购买/收藏/行为多少次，或购买/浏览某产品的客户有多少=>product_action_query，params给product_name和action_type。\n"
        "参数化缺口训练：问寿命、通胀、回报率、退休后每月目标消费变化下最低需积攒=>param_required_saving，params给life_expectancy、inflation_rate、return_rate、change_after_years、target_monthly_expense。\n"
        "产品收益期限训练：问某产品按某期限/某收益率情景可积累多少钱=>product_projection，params给product_name、years/months、return_scenario(min/mid/max/range)。\n"
        "缺口范围训练：问某产品不同收益率下养老金缺口范围/能否覆盖=>gap_range_by_product，params给product_name；如未指定产品可用product_scenarios。\n"
        "最高/最低复杂表达训练："
        "最高/最低+客户字段(年龄、净资产、收入、支出、养老金、企业年金)=>aggregate_query；"
        "收益最高/收益率最高/年化最高=>ranked_product_query，params.rank_metric='return', rank_direction='max'；"
        "风险最低/波动最低=>ranked_product_query，params.rank_metric='risk', rank_direction='min'；"
        "缺口最低/资金缺口最小=>ranked_product_query，params.rank_metric='gap', rank_direction='min'；"
        "覆盖率最高/最能覆盖=>ranked_product_query，params.rank_metric='coverage', rank_direction='max'；"
        "最高收益率/最低收益率情景下测算=>product_projection或gap_range_by_product，params.return_scenario='max'或'min'。\n"
        "产品库理解：现金理财R1年化1.5%灵活申赎；定期存款R1年化2%期限5年；短债R2年化2.1%-2.7%期限2年；固收+R3年化0.5%-8%建议2年以上；权益R4/R5年化-4%-16%建议5年以上；年金险R1 IRR2.5%退休后起领直至身故。\n"
        f"问题：{q}\n"
        "JSON格式：{\"intent\":\"...\",\"user_id\":\"Vxxxxxx或空\",\"is_hypothesis\":true或false,\"params\":{},\"views\":{}}"
    )
    data = parse_json_obj(call_one_api(prompt, max_tokens=120, enabled=ENABLE_LLM_ROUTE))
    intent = str(data.get("intent", "unknown")).strip()
    allowed = {
        "report", "kyc", "readiness", "risk_analysis", "max_return_alloc", "min_risk_alloc",
        "goal_adjustment", "goal_adjustment_detail", "longevity_product", "behavior_preference",
        "future_purchase", "retirement_age", "months_to_retirement", "retire_expense",
        "required_saving", "available_saving", "living_need", "pension_pv",
        "extra_monthly_saving", "min_required_return", "aggregate_query",
        "behavior_features", "product_scenarios", "stage_preference_alloc",
        "product_action_query", "param_required_saving", "product_projection",
        "gap_range_by_product", "ranked_product_query", "unknown",
    }
    data["intent"] = intent if intent in allowed else "unknown"
    user = data.get("user_id")
    if isinstance(user, str):
        m = re.search(r"V\d{6}", user, re.I)
        data["user_id"] = m.group(0).upper() if m else ""
    else:
        data["user_id"] = ""
    if not isinstance(data.get("params"), dict):
        data["params"] = {}
    if not isinstance(data.get("views"), dict):
        data["views"] = {}
    if not isinstance(data.get("is_hypothesis"), bool):
        data["is_hypothesis"] = is_hypothesis(q)
    return data


def llm_intent_route(q):
    return llm_question_plan(q).get("intent", "unknown")


def answer_by_intent(intent, q, user_id, cus, plan=None):
    params = plan.get("params", {}) if isinstance(plan, dict) else {}
    if intent == "report":
        return answer_report(user_id, cus, q)
    if intent == "kyc":
        return answer_kyc(user_id, cus)
    if intent == "readiness":
        return answer_readiness(cus)
    if intent == "risk_analysis":
        return answer_risk_analysis(cus)
    if intent == "max_return_alloc":
        p = max_return_product(cus)
        return f"{p['name']}配置100%"
    if intent == "min_risk_alloc":
        return min_risk_allocation(cus)
    if intent == "stage_preference_alloc":
        return stage_preference_allocation(user_id, cus)
    if intent == "goal_adjustment":
        return answer_goal_adjustment(cus)
    if intent == "goal_adjustment_detail":
        return answer_goal_adjustment_detail(cus)
    if intent == "longevity_product":
        return "年金险"
    if intent == "behavior_preference":
        bs = behavior_summary(user_id)
        ratio = 0 if bs["total"] == 0 else bs["pref_cnt"] / bs["total"] * 100
        return f"客户偏好{bs['pref']}，相关行为{bs['pref_cnt']}次，占财富类行为{rint(ratio)}%。"
    if intent == "behavior_features":
        bf = user_behavior_features(user_id)
        last = bf.get("last") or {}
        last_text = f"，最近一次为{last.get('action_typ')}{last.get('product')}" if last else ""
        return f"客户财富类行为{bf['total_cnt']}次，活跃{bf['active_days']}天，偏好{bf['pref']}，相关行为{bf['pref_cnt']}次{last_text}。"
    if intent == "product_scenarios":
        return product_scenario_text(cus)
    if intent == "product_projection":
        return answer_product_projection(cus, params)
    if intent == "gap_range_by_product":
        return answer_gap_range_by_product(cus, params)
    if intent == "ranked_product_query":
        return answer_ranked_product_query(cus, params)
    if intent == "product_action_query":
        return answer_product_action_query(plan, user_id)
    if intent == "future_purchase":
        return scored_purchase_product(user_id) or preferred_product(user_id, only_purchase=True) or preferred_product(user_id) or "现金理财"
    if intent == "retirement_age":
        return fmt_age_month(retirement_age_months(cus["Age"], cus["Gender"]))
    if intent == "months_to_retirement":
        return fmt_year_month(months_to_retirement(cus))
    if intent == "retire_expense":
        return yuan(retirement_monthly_expense(cus))
    if intent == "required_saving":
        yrs = params.get("change_after_years")
        inf_rate = params.get("inflation_rate")
        life = params.get("life_expectancy")
        try:
            yrs = int(yrs) if yrs not in ("", None) else None
        except Exception:
            yrs = None
        try:
            inf_rate = float(inf_rate) if inf_rate not in ("", None) else None
        except Exception:
            inf_rate = None
        try:
            life = int(life) if life not in ("", None) else DEFAULT_LIFE_EXPECTANCY
        except Exception:
            life = DEFAULT_LIFE_EXPECTANCY
        if yrs is not None and inf_rate is not None:
            return yuan(required_saving(cus, life_expectancy=life, pre_inflation=DEFAULT_INFLATION, post_inflation=inf_rate, change_after_years=yrs, later_inflation=inf_rate))
        target = params.get("target_monthly_expense")
        try:
            target = float(target) if target not in ("", None) else None
        except Exception:
            target = None
        if target:
            return yuan(required_saving_with_target_expense(cus, target, life))
        return yuan(required_saving(cus, life_expectancy=life))
    if intent == "param_required_saving":
        return answer_param_required_saving(cus, params)
    if intent == "available_saving":
        return yuan(available_saving(cus))
    if intent == "living_need":
        living_need, _, _, _ = required_breakdown(cus)
        return yuan(living_need)
    if intent == "pension_pv":
        _, pension_pv, _, _ = required_breakdown(cus)
        return yuan(pension_pv)
    if intent == "extra_monthly_saving":
        return yuan(extra_monthly_saving_needed(cus))
    if intent == "min_required_return":
        return f"{rint(min_required_return(cus) * 100)}%"
    return None


def answer_high_confidence(q, user_id, cus):
    if not cus:
        return None
    asks_longevity_product = (
        ("配置" in q or "产品" in q or "增加什么" in q or "对冲" in q or "应对" in q)
        and ("寿命" in q or "人均寿命" in q or "长寿" in q)
        and ("延长" in q or "增加" in q or "90岁" in q or "长寿风险" in q)
        and not any(w in q for w in ("多少钱", "积攒", "缺口", "现值", "支出"))
    )
    if asks_longevity_product:
        return "年金险"
    if ("未来一个星期" in q or "未来一周" in q or "未来7天" in q or "下周" in q) and ("最可能购买" in q or "可能买" in q or "预测" in q) and user_id:
        return scored_purchase_product(user_id) or preferred_product(user_id, only_purchase=True) or preferred_product(user_id) or "现金理财"
    if "收益最大化" in q or "投资收益最大化" in q:
        p = max_return_product(cus)
        return f"{p['name']}配置100%"
    if ("收益最高" in q or "收益率最高" in q or "年化最高" in q) and "产品" in q:
        return answer_ranked_product_query(cus, {"rank_metric": "return", "rank_direction": "max"})
    if ("收益最低" in q or "收益率最低" in q or "年化最低" in q) and "产品" in q:
        return answer_ranked_product_query(cus, {"rank_metric": "return", "rank_direction": "min"})
    if ("风险最低" in q or "波动最低" in q or "风险最小" in q) and "产品" in q:
        return answer_ranked_product_query(cus, {"rank_metric": "risk", "rank_direction": "min"})
    if ("缺口最低" in q or "缺口最小" in q or "资金缺口最小" in q) and "产品" in q:
        return answer_ranked_product_query(cus, {"rank_metric": "gap", "rank_direction": "min"})
    if ("覆盖率最高" in q or "最能覆盖" in q) and "产品" in q:
        return answer_ranked_product_query(cus, {"rank_metric": "coverage", "rank_direction": "max"})
    if "最小化风险波动" in q or "风险波动" in q:
        return min_risk_allocation(cus)
    if "退休时" in q and ("每月需要支出" in q or "每月支出" in q or "支出多少钱" in q):
        return yuan(retirement_monthly_expense(cus))
    if "最低需要积攒" in q or "最低需积攒" in q or "养老金缺口" in q or "资金缺口" in q:
        yrs = extract_year_after(q)
        inf_rate = extract_percent(q, None)
        if yrs is not None and inf_rate is not None and ("提升" in q or "提高" in q or "上升" in q or "变为" in q or "变成" in q or "维持" in q):
            return yuan(required_saving(cus, pre_inflation=DEFAULT_INFLATION, post_inflation=inf_rate, change_after_years=yrs, later_inflation=inf_rate))
    goal_words = ("能否达成", "能不能达成", "是否达成", "能否实现", "能不能实现", "是否可以达标", "能否达标", "能不能达标", "如何调整", "怎么调整", "不足怎么办", "不能达成")
    deposit_words = ("全部投资定期存款", "全投定期", "只买定期", "默认投资方案", "全部投资")
    if any(w in q for w in goal_words) or (any(w in q for w in deposit_words) and any(w in q for w in ("达成", "达标", "实现", "调整"))):
        if any(w in q for w in ("为什么", "原因", "解释", "测算过程", "详细")):
            return answer_goal_adjustment_detail(cus)
        return answer_goal_adjustment(cus)
    return None


def run(inf):
    q = normalize_numeric_text((inf or "").strip().replace(" ", "").replace("\u3000", ""))
    if not q:
        return ""
    try:
        load_session_state()
        plan = llm_question_plan(q) if ENABLE_LLM_FIRST else {}
        user_id = (plan.get("user_id") if isinstance(plan, dict) else "") or extract_user_id(q) or LAST_USER_ID

        asks_longevity_product = (
            ("配置" in q or "产品" in q or "增加什么" in q or "对冲" in q or "应对" in q)
            and ("寿命" in q or "人均寿命" in q or "长寿" in q)
            and ("延长" in q or "增加" in q or "90岁" in q or "长寿风险" in q)
            and not any(w in q for w in ("多少钱", "积攒", "缺口", "现值", "支出"))
        )
        if asks_longevity_product or (isinstance(plan, dict) and plan.get("intent") == "longevity_product"):
            return "年金险"

        cus = get_customer(user_id) if user_id else None
        if plan:
            update_session_views_from_plan(user_id, q, plan)
        else:
            update_session_views(user_id, q)
        save_session_state()

        high_confidence = answer_high_confidence(q, user_id, cus)
        if high_confidence is not None:
            return high_confidence

        if cus and isinstance(plan, dict) and plan.get("intent") and plan.get("intent") != "unknown":
            if plan["intent"] == "aggregate_query":
                agg_answer = answer_plan_aggregate(plan)
                if agg_answer is not None:
                    return agg_answer
            routed_answer = answer_by_intent(plan["intent"], q, user_id, cus, plan)
            if routed_answer is not None:
                return routed_answer

        if isinstance(plan, dict) and plan.get("intent") == "aggregate_query":
            agg_answer = answer_plan_aggregate(plan)
            if agg_answer is not None:
                return agg_answer
        if isinstance(plan, dict) and plan.get("intent") == "product_action_query":
            action_answer = answer_product_action_query(plan, user_id)
            if action_answer is not None:
                return action_answer

        agg = answer_aggregate(q)
        if agg is not None:
            return agg

        if ("未来一个星期" in q or "未来一周" in q or "未来7天" in q or "下周" in q) and ("最可能购买" in q or "可能买" in q or "预测" in q) and user_id:
            return scored_purchase_product(user_id) or preferred_product(user_id, only_purchase=True) or preferred_product(user_id) or "现金理财"

        if not cus:
            ans = call_one_api(f"请直接回答这个养老规划相关问题：{q}", max_tokens=120)
            return ans or "暂无法回答"

        if "建议书" in q or ("养老规划" in q and "生成" in q):
            return answer_report(user_id, cus, q)

        if "KYC" in q.upper() or "客户画像" in q or "财务状况" in q or "收支是否健康" in q:
            return answer_kyc(user_id, cus)

        if "养老准备" in q or "准备是否充分" in q or "是否充分" in q or "能否覆盖" in q:
            return answer_readiness(cus)

        if "主要风险" in q or "风险分析" in q or "有哪些风险" in q:
            return answer_risk_analysis(cus)

        if "每月" in q and ("多存" in q or "多储蓄" in q or "额外储蓄" in q or "额外存" in q):
            return yuan(extra_monthly_saving_needed(cus))

        if ("最低" in q or "至少" in q) and ("收益率" in q or "年化" in q):
            return f"{rint(min_required_return(cus) * 100)}%"

        if ("退休后每月" in q or "退休后月" in q) and ("需要准备" in q or "最低需要" in q or "缺口" in q or "积攒" in q):
            target = extract_money_value(q)
            if target:
                return yuan(required_saving_with_target_expense(cus, target))

        if "收益最大化" in q or "投资收益最大化" in q:
            p = max_return_product(cus)
            return f"{p['name']}配置100%"

        if "最小化风险波动" in q or "风险波动" in q:
            return min_risk_allocation(cus)

        field = answer_field(q, cus)
        if field is not None:
            return field

        if ("行为偏好" in q or "偏好分析" in q or ("为什么" in q and "推荐" in q)):
            bs = behavior_summary(user_id)
            ratio = 0 if bs["total"] == 0 else bs["pref_cnt"] / bs["total"] * 100
            return f"客户偏好{bs['pref']}，相关行为{bs['pref_cnt']}次，占财富类行为{rint(ratio)}%。"

        if "行为最多" in q or "最多" in q and "产品" in q or ("偏好" in q and "产品" in q):
            act_filter = action_filter_from_question(q)
            return preferred_product_with_filter(user_id, act_filter) or preferred_product(user_id) or "现金理财"

        product_names = [p["name"] for p in PRODUCTS]
        matched_product = next((p for p in product_names if p in q), None)
        if matched_product and ("多少次" in q or "几次" in q or "行为" in q or "浏览" in q or "购买" in q or "收藏" in q):
            return f"{product_count(user_id, matched_product, action_filter_from_question(q))}次"

        if ("总共" in q or "一共" in q) and ("行为" in q or "记录" in q):
            return f"{product_count(user_id)}次"

        if "退休年龄" in q or ("多少岁" in q and "退休" in q):
            return fmt_age_month(retirement_age_months(cus["Age"], cus["Gender"]))

        if "距离退休" in q or ("还有多久" in q and "退休" in q):
            return fmt_year_month(months_to_retirement(cus))

        if "退休时" in q and ("每月需要支出" in q or "每月支出" in q or "支出多少钱" in q):
            return yuan(retirement_monthly_expense(cus))

        if "退休后预计总需求" in q or "退休后总需求" in q or "退休后生活费" in q:
            living_need, _, _, _ = required_breakdown(cus)
            return yuan(living_need)

        if "养老金现值" in q or "退休金现值" in q:
            _, pension_pv, _, _ = required_breakdown(cus)
            return yuan(pension_pv)

        if "最低需要积攒" in q or "最低需积攒" in q or "养老金缺口" in q or "资金缺口" in q:
            yrs = extract_year_after(q)
            inf_rate = extract_percent(q, DEFAULT_INFLATION)
            if yrs is not None and inf_rate is not None and ("提升" in q or "提高" in q or "上升" in q or "变为" in q or "变成" in q or "维持" in q):
                return yuan(
                    required_saving(
                        cus,
                        pre_inflation=DEFAULT_INFLATION,
                        post_inflation=inf_rate,
                        change_after_years=yrs,
                        later_inflation=inf_rate,
                    )
                )
            views = merged_views(user_id, q)
            life = int(views.get("life_expectancy", extract_age_value(q, DEFAULT_LIFE_EXPECTANCY) if "寿命" in q else DEFAULT_LIFE_EXPECTANCY))
            if views.get("target_monthly_expense"):
                return yuan(required_saving_with_target_expense(cus, float(views["target_monthly_expense"]), life))
            return yuan(required_saving(cus, life_expectancy=life))

        if "可以积攒" in q or "能积攒" in q or "可积累" in q or "攒下" in q or "积累多少钱" in q:
            return yuan(available_saving(cus))

        goal_words = ("能否达成", "能不能达成", "是否达成", "能否实现", "能不能实现", "是否可以达标", "能否达标", "能不能达标", "如何调整", "怎么调整", "不足怎么办", "不能达成")
        deposit_words = ("全部投资定期存款", "全投定期", "只买定期", "默认投资方案", "全部投资")
        if any(w in q for w in goal_words) or (any(w in q for w in deposit_words) and any(w in q for w in ("达成", "达标", "实现", "调整"))):
            if any(w in q for w in ("为什么", "原因", "解释", "测算过程", "详细")):
                return answer_goal_adjustment_detail(cus)
            return answer_goal_adjustment(cus)

        route_plan = plan if plan else llm_question_plan(q)
        intent = route_plan.get("intent", "unknown") if isinstance(route_plan, dict) else "unknown"
        routed_answer = answer_by_intent(intent, q, user_id, cus, route_plan)
        if routed_answer is not None:
            return routed_answer

        ans = call_one_api(f"请直接回答这个养老规划相关问题：{q}", max_tokens=120)
        return ans or "暂无法回答"
    except Exception:
        return "暂无法回答"


if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else ""
    sys.stdout.write(run(question))
