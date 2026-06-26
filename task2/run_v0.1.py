# -*- coding: utf-8 -*-
import json
import math
import os
import re
import sys
import urllib.request

import pymysql


DB_HOST = os.getenv("TASK2_DB_HOST", "")
DB_PORT = int(os.getenv("TASK2_DB_PORT", "3306"))
DB_USER = os.getenv("TASK2_DB_USER", "test_user")
DB_PASSWORD = os.getenv("TASK2_DB_PASSWORD", "")
DB_NAME = os.getenv("TASK2_DB_NAME", "cmb_contest")
BASE_TABLE = os.getenv("TASK2_BASE_TABLE", "train_base_table")
ACTION_TABLE = os.getenv("TASK2_ACTION_TABLE", "train_action_table")

ONE_API_URL = os.getenv("ONE_API_URL", "https://one-api-other.nowcoder.com/v1/chat/completions")
ONE_API_KEY = os.getenv("ONE_API_KEY", "")
ONE_API_MODEL = os.getenv("ONE_API_MODEL", "qwen3.6-flash")
ENABLE_LLM = os.getenv("TASK2_ENABLE_LLM", "0") == "1"

# Only helps when the evaluator imports run() in one long-lived process.
# CLI parallel evaluation remains safe because this state is not written to disk.
SESSION_VIEWS = {}

CURRENT_YEAR = 2025
CURRENT_MONTH = 3
DEFAULT_INFLATION = 0.02
DEFAULT_RETURN = 0.02
DEFAULT_LIFE_EXPECTANCY = 80

PRODUCTS = [
    {"name": "ֽ", "risk": 1, "ret": 0.015},
    {"name": "ڴ", "risk": 1, "ret": 0.020},
    {"name": "ծƷ", "risk": 2, "ret": 0.024},
    {"name": "+Ʒ", "risk": 3, "ret": 0.0425},
    {"name": "ȨƷ", "risk": 4, "ret": 0.060},
    {"name": "", "risk": 1, "ret": 0.025},
]


def safe_table(name):
    if not re.fullmatch(r"[A-Za-z0-9_]+", name or ""):
        raise ValueError("bad table name")
    return f"`{name}`"


BASE = safe_table(BASE_TABLE)
ACTION = safe_table(ACTION_TABLE)


def db_conn():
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


def call_one_api(prompt, max_tokens=240):
    if not ENABLE_LLM or not ONE_API_KEY or ONE_API_KEY == "YOUR_ONE_API_KEY":
        return None
    system_prompt = (
        "Ϲ滮ֻ֡մ𰸣̡JSON͡"
        "裺ǰ2025-03-31пͻգ"
        "δͨ껯2%µĬͶʻر껯2%¸"
        "ĬԤ80ꣻĬϸɲӳݣ"
        "ݺϽʷֲƫΪ0"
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
    return f"{rint(x)}Ԫ"


def num(x, default=0.0):
    if x is None:
        return default
    return float(x)


def extract_user_id(q):
    m = re.search(r"V\d{6}", q, re.I)
    return m.group(0).upper() if m else None


def extract_percent(q, default=None):
    m = re.search(r"(\d+(?:\.\d+)?)\s*%", q)
    return float(m.group(1)) / 100 if m else default


def extract_year_after(q):
    m = re.search(r"(\d+)\s*", q)
    return int(m.group(1)) if m else None


def extract_age_value(q, default=None):
    m = re.search(r"(\d+)\s*", q)
    return int(m.group(1)) if m else default


def is_hypothesis(q):
    return any(w in q for w in ("", "", "", "", ""))


def update_views(user_id, q):
    if not user_id or is_hypothesis(q):
        return
    view = SESSION_VIEWS.setdefault(user_id, {})
    if "ˮƽ½" in q or "άˮƽ" in q:
        view["goal"] = "ݺάֵǰˮƽ½"
    if "Сղ" in q or "ղ" in q:
        view["allocation"] = "min_risk"
    elif "" in q or "Ͷ" in q:
        view["allocation"] = "max_return"
    if "Ԥ" in q or "˾" in q:
        life = extract_age_value(q)
        if life:
            view["life_expectancy"] = life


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
        "WHEN rsk_lvl IN ('R4','R5') AND prod_typ='' THEN 'ȨƷ' "
        "WHEN rsk_lvl='R2' AND prod_typ IN ('','') THEN 'ծƷ' "
        "WHEN rsk_lvl='R3' AND prod_typ IN ('','') THEN '+Ʒ' "
        "WHEN prod_sub_typ='һ' AND prod_typ='' THEN 'ڴ' "
        "WHEN prod_sub_typ='ֽ' THEN 'ֽ' "
        "WHEN prod_sub_typ IN ('˰','') THEN '' "
        "ELSE '' END"
    )


def retirement_delay_months(age, gender):
    base_age = 60 if "" in str(gender) else 55
    birth_year = CURRENT_YEAR - int(age)
    old_retire_year = birth_year + base_age
    months_from_policy = (old_retire_year - 2025) * 12 + (CURRENT_MONTH - 1)
    delay = max(0, math.ceil(months_from_policy / 4))
    return min(36, delay)


def retirement_age_months(age, gender):
    base_age = 60 if "" in str(gender) else 55
    return base_age * 12 + retirement_delay_months(age, gender)


def months_to_retirement(cus):
    return max(0, retirement_age_months(cus["Age"], cus["Gender"]) - int(cus["Age"]) * 12)


def fmt_year_month(months):
    y, m = divmod(int(months), 12)
    if m == 0:
        return f"{y}"
    if y == 0:
        return f"{m}"
    return f"{y}{m}"


def fmt_age_month(total_months):
    y, m = divmod(int(total_months), 12)
    if m == 0:
        return f"{y}"
    return f"{y}{m}"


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


def preferred_product(user_id, only_purchase=False):
    act_filter = "AND action_typ=''" if only_purchase else ""
    pc = product_case()
    row = query_one(
        f"""SELECT product, COUNT(*) AS cnt
            FROM (
                SELECT {pc} AS product
                FROM {ACTION}
                WHERE user_id=%s AND prod_typ NOT IN ('ǲƸ') {act_filter}
            ) t
            WHERE product<>''
            GROUP BY product
            ORDER BY cnt DESC, product
            LIMIT 1""",
        (user_id,),
    )
    return row["product"] if row else None


def product_behavior_count(user_id, product):
    pc = product_case()
    row = query_one(
        f"""SELECT COUNT(*) AS cnt
            FROM (
                SELECT {pc} AS product
                FROM {ACTION}
                WHERE user_id=%s AND prod_typ NOT IN ('ǲƸ')
            ) t
            WHERE product=%s""",
        (user_id, product),
    )
    return int(row["cnt"]) if row else 0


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
        return f"{p['name']}100%"
    _, _, main, full_fv = sorted(candidates, key=lambda x: (x[0], x[1]))[0]
    main_pct = int(math.ceil(need / full_fv * 100 - 1e-12))
    rest = max(0, 100 - main_pct)
    cash = min(10, rest)
    annuity = rest - cash
    parts = [f"{main['name']}{main_pct}%"]
    if cash:
        parts.append(f"ֽ{cash}%")
    if annuity:
        parts.append(f"{annuity}%")
    return "".join(parts)


def answer_aggregate(q):
    if "ƽ" in q and "ȨƷ" in q:
        m = re.search(r"(\d+)\s*", q)
        min_cnt = int(m.group(1)) if m else 2
        row = query_one(
            f"""WITH T AS (
                    SELECT user_id, COUNT(*) AS view_cnt
                    FROM {ACTION}
                    WHERE action_typ IN ('','ֲ')
                      AND prod_typ=''
                      AND rsk_lvl IN ('R4','R5')
                    GROUP BY user_id
                    HAVING view_cnt >= %s
                )
                SELECT AVG(b.Age) AS avg_age
                FROM T INNER JOIN {BASE} b ON b.User_ID=T.user_id""",
            (min_cnt,),
        )
        return f"{rint(num(row['avg_age']))}"

    if "" in q and ("ٿͻ" in q or "ж" in q):
        m = re.search(r"\s*(\d+)\s*?(|||)?", q)
        if not m:
            m = re.search(r"(\d+)\s*?(|||)", q)
        if not m:
            m = re.search(r"(ڵ||||Сڵ||)\s*(\d+)\s*?", q)
            if m:
                word, age_text = m.group(1), m.group(2)
                age = int(age_text)
                if word in ("ڵ", "", ""):
                    op = ">="
                elif word == "":
                    op = ">"
                elif word in ("Сڵ", ""):
                    op = "<="
                else:
                    op = "<"
                cnt = scalar(f"SELECT COUNT(*) AS cnt FROM {BASE} WHERE Age {op} %s", (age,))
                return f"{int(cnt)}"
        if m:
            age = int(m.group(1))
            word = m.group(2) or ""
            if "" in word:
                op = "<=" if "" in word else "<"
            else:
                op = ">=" if "" in word else ">"
            cnt = scalar(f"SELECT COUNT(*) AS cnt FROM {BASE} WHERE Age {op} %s", (age,))
            return f"{int(cnt)}"

    m = re.search(r"(R[1-5])\s*()?ͻ.*(|)", q, re.I)
    if m:
        rsk = m.group(1).upper()
        cnt = scalar(f"SELECT COUNT(*) AS cnt FROM {BASE} WHERE Rsk_Cd=%s", (rsk,))
        return f"{int(cnt)}"
    return None


def answer_field(q, cus):
    if ("" in q or "" in q) and "ٿͻ" not in q and "ƽ" not in q:
        return f"{int(cus['Age'])}"
    if "" in q:
        return yuan(num(cus["Monthly_Income"]) - num(cus["Monthly_Expend"]))

    fields = [
        ("", "Rsk_Cd", ""),
        ("յȼ", "Rsk_Cd", ""),
        ("", "Rsk_Cd", ""),
        ("ʲ", "Net_Asset", "Ԫ"),
        ("", "Monthly_Income", "Ԫ"),
        ("ÿ", "Monthly_Income", "Ԫ"),
        ("֧", "Monthly_Expend", "Ԫ"),
        ("ÿ֧", "Monthly_Expend", "Ԫ"),
        ("ݽ", "Pension", "Ԫ"),
        ("ҵ", "Enterprise_Ann", "Ԫ"),
        ("Ա", "Gender", ""),
    ]
    for key, col, unit in fields:
        if key in q:
            val = cus[col]
            return yuan(num(val)) if unit == "Ԫ" else str(val)
    return None


def answer_goal_adjustment(cus):
    need = required_saving(cus)
    base_fv = available_saving(cus, DEFAULT_RETURN)
    if base_fv >= need:
        return "ܴĿ"
    for p in sorted(allowed_products(cus), key=lambda x: (x["risk"], x["ret"])):
        if p["name"] == "ڴ":
            continue
        if available_saving(cus, p["ret"]) >= need:
            return f"ܣҪΪͶ{p['name']}"
    p = max_return_product(cus)
    return f"ܣÿ½ಢ{p['name']}"


def answer_report(user_id, cus):
    views = SESSION_VIEWS.get(user_id, {})
    life_expectancy = int(views.get("life_expectancy", DEFAULT_LIFE_EXPECTANCY))
    retire_months = months_to_retirement(cus)
    retire_age = fmt_age_month(retirement_age_months(cus["Age"], cus["Gender"]))
    retire_exp = retirement_monthly_expense(cus)
    living_need, pension_pv, enterprise, need = required_breakdown(cus, life_expectancy=life_expectancy)
    avail = available_saving(cus)
    gap = max(0.0, need - avail)
    pref = preferred_product(user_id) or "ֽ"
    pref_cnt = product_behavior_count(user_id, pref)
    alloc = max_return_product(cus)["name"] + "100%" if views.get("allocation") == "max_return" else min_risk_allocation(cus)
    goal = views.get("goal", "ݺάֵǰˮƽ½")
    return (
        f"1. ͻID{user_id}䣺{int(cus['Age'])}꣬Ա{cus['Gender']}{cus['Rsk_Cd']}"
        f"ǰʲ{yuan(num(cus['Net_Asset']))}ÿ½ࣺ{yuan(num(cus['Monthly_Income']) - num(cus['Monthly_Expend']))}"
        f"{yuan(num(cus['Monthly_Income']))}֧{yuan(num(cus['Monthly_Expend']))}"
        f"ÿݽ{yuan(num(cus['Pension']))}ҵ{yuan(num(cus.get('Enterprise_Ann')))}\n"
        f"2. 裺Ԥ{life_expectancy}꣬ͨ2%ĬͶʻر2%{retire_age}{fmt_year_month(retire_months)}\n"
        f"3. Ŀ꣺{goal}ʱÿ֧Լ{yuan(retire_exp)}\n"
        f"4. ݺƸ㣺ݺԤ{yuan(living_need)}ϽֵԼ{yuan(pension_pv)}ҵ{yuan(enterprise)}ʱ{yuan(need)}Ĭ϶ڴʱɻ{yuan(avail)}ʽȱԼ{yuan(gap)}\n"
        f"5. ƷƫãݿͻΪ¼ͻƫ{pref}Ʒ"
        f"{f'Ϊ{pref_cnt}' if pref_cnt else ''}\n"
        f"6. ʲ÷ʽ巽{'' if views.get('allocation') == 'max_return' else 'Сղ'}{alloc}\n"
        f"7. 飺鶨ڼ롢֧Ŀ仯ʽ𣬲ڷճʱŻá"
    )


def run(inf):
    q = (inf or "").strip().replace(" ", "").replace("\u3000", "")
    if not q:
        return ""
    try:
        agg = answer_aggregate(q)
        if agg is not None:
            return agg

        user_id = extract_user_id(q)
        cus = get_customer(user_id) if user_id else None
        update_views(user_id, q)

        if "Ԥδ˾" in q or ("" in q and ("ӳ" in q or "" in q)):
            return ""

        if "δһ" in q and "ܹ" in q and user_id:
            return preferred_product(user_id, only_purchase=True) or preferred_product(user_id) or "ֽ"

        if not cus:
            ans = call_one_api(f"ֱӻشϹ滮⣺{q}", max_tokens=120)
            return ans or "޷ش"

        if "" in q or ("Ϲ滮" in q and "" in q):
            return answer_report(user_id, cus)

        field = answer_field(q, cus)
        if field is not None:
            return field

        if "Ϊ" in q or ("ƫ" in q and "Ʒ" in q):
            return preferred_product(user_id) or "ֽ"

        if "" in q or ("" in q and "" in q):
            return fmt_age_month(retirement_age_months(cus["Age"], cus["Gender"]))

        if "" in q or ("ж" in q and "" in q):
            return fmt_year_month(months_to_retirement(cus))

        if "ʱ" in q and ("ÿҪ֧" in q or "ÿ֧" in q or "֧Ǯ" in q):
            return yuan(retirement_monthly_expense(cus))

        if "ݺԤ" in q or "ݺ" in q or "ݺ" in q:
            living_need, _, _, _ = required_breakdown(cus)
            return yuan(living_need)

        if "Ͻֵ" in q or "ݽֵ" in q:
            _, pension_pv, _, _ = required_breakdown(cus)
            return yuan(pension_pv)

        if "Ҫ" in q or "" in q or "Ͻȱ" in q or "ʽȱ" in q:
            yrs = extract_year_after(q)
            inf_rate = extract_percent(q, DEFAULT_INFLATION)
            if yrs is not None and inf_rate is not None and ("" in q or "Ϊ" in q or "ά" in q):
                return yuan(
                    required_saving(
                        cus,
                        pre_inflation=DEFAULT_INFLATION,
                        post_inflation=inf_rate,
                        change_after_years=yrs,
                        later_inflation=inf_rate,
                    )
                )
            life = extract_age_value(q, DEFAULT_LIFE_EXPECTANCY) if "" in q else DEFAULT_LIFE_EXPECTANCY
            return yuan(required_saving(cus, life_expectancy=life))

        if "Ի" in q or "ܻ" in q or "ɻ" in q or "" in q or "۶Ǯ" in q:
            return yuan(available_saving(cus))

        if "ܷ" in q or "ܴܲ" in q or "ε" in q:
            return answer_goal_adjustment(cus)

        if "" in q or "Ͷ" in q:
            p = max_return_product(cus)
            return f"{p['name']}100%"

        if "Сղ" in q or "ղ" in q:
            return min_risk_allocation(cus)

        ans = call_one_api(f"ֱӻشϹ滮⣺{q}", max_tokens=120)
        return ans or "޷ش"
    except Exception:
        return "޷ش"


if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else ""
    sys.stdout.write(run(question))
