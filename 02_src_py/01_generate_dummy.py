"""
01_generate_dummy.py
====================
個人住民税予測モデル - Step1: ダミーデータ生成

全国統計をもとに、確定申告書第1表の項目を持つ個人データを年度ごとに作る。
実データがある場合は、01_src_sql/00_CsvCreate.sql で CSV を作り、03 から始める。
統計の出典の一覧は、03_notebooks/01_generate_dummy.ipynb の冒頭にある。

【実行例】
  uv run python 02_src_py/01_generate_dummy.py
  uv run python 02_src_py/01_generate_dummy.py --n 50000   # 1年あたり5万件

【出力】
  data/01out_individual_raw.csv  （02・03 が読む）
"""
import argparse
import os
import numpy as np
import pandas as pd

# 02_src_py/ の中から実行したときも、data/ などの相対パスが通るようにルートへ移る
if os.path.basename(os.getcwd()) == "02_src_py":
    os.chdir("..")

from tax_reform import (
    compute_salary_income,
    compute_pension_income,
    compute_basic_deduction,
    estimate_furusato_resident_deduction,
    compute_non_taxable_flag,
    get_housing_credit_upper,
)
from config import (
    RANDOM_SEED, N_PER_YEAR, TURNOVER_RATE, POPULATION_GROWTH_RATES, GENDER_RATIO,
    AGE_GROUPS, AGE_WEIGHTS, AGE_RANGE_BY_GROUP, AGE_BINS,
    HOUSING_PARAMS, HOUSING_PROB_BY_AGE,
    FURUSATO_PARAMS, RAW_DATA_PATH,
    TRAIN_YEARS, TEST_YEAR, ALL_INCOME_COLS, DEDUCTION_COLS,
    APPLY_WAGE_GROWTH, SALARY_GROWTH_RATES, PENSION_GROWTH_RATES,
)

OUTPUT_PATH = RAW_DATA_PATH

# ─── 住民税の所得控除の額・上限（所得税より低い） ────────────────────────────
_LIFE_INS_UPPER       = 70_000   # 生命保険料控除（住民税）
_EARTHQUAKE_INS_UPPER = 25_000   # 地震保険料控除（住民税）
_DISABILITY_AMOUNT    = 260_000  # 障害者控除（普通）
_WIDOW_AMOUNT         = 260_000  # 寡婦控除

# 年齢区分を変えたときの直し忘れを止める（住宅ローン控除の割合は、キーがないと 0 になり気づけない）
assert len(AGE_WEIGHTS) == len(AGE_GROUPS), "config の AGE_WEIGHTS の個数が年齢区分の数と違う"
assert set(HOUSING_PROB_BY_AGE) == set(AGE_GROUPS), "config の HOUSING_PROB_BY_AGE のキーが年齢区分と違う"


def _generate_ages(rng: np.random.Generator, n: int) -> np.ndarray:
    """AGE_WEIGHTS の割合で年齢区分を選び、その中の実年齢を返す"""
    group_idx = rng.choice(len(AGE_GROUPS), size=n, p=AGE_WEIGHTS)
    ages = np.zeros(n, dtype=int)
    for gi, g in enumerate(AGE_GROUPS):
        lo, hi = AGE_RANGE_BY_GROUP[g]
        mask = group_idx == gi
        if mask.any():
            ages[mask] = rng.integers(lo, hi + 1, size=mask.sum())
    return ages


def _age_to_group(ages: np.ndarray) -> np.ndarray:
    """実年齢を年齢区分のラベル（'20-24' 等）に変える"""
    # AGE_BINS の両端（0 と 200）を除いた境目で、何番目の区分かを求める
    return np.array(AGE_GROUPS)[np.digitize(ages, AGE_BINS[1:-1])]


def _spouse_special_deduction(has_spouse_special: np.ndarray) -> np.ndarray:
    """配偶者特別控除。実際は配偶者の所得（48万〜133万円）で段階的に減るが、ダミーでは一律33万円とする"""
    return np.where(has_spouse_special, 330_000, 0).astype(int)


def _gen_rare(rng, n, prob, mean, std):
    """確率 prob の人だけが持つ所得を作る（0円以上）"""
    return np.where(
        rng.random(n) < prob,
        np.abs(rng.normal(mean, std, n)).round(0),
        0,
    ).astype(int)


def _cumulative_factor(rates: dict, year: int) -> float:
    """rates の最初の年から year までの累積の上昇率（APPLY_WAGE_GROWTH=False なら 1.0）"""
    if not APPLY_WAGE_GROWTH:
        return 1.0
    base = min(rates.keys())
    f = 1.0
    for y in range(base + 1, year + 1):
        f *= rates.get(y, 1.0)
    return f


def _gen_non_salary_incomes(rng, n, age_arr):
    """給与以外の所得を作る（基準年・新規流入者で共通）"""
    inc = {}
    # 事業・不動産・配当・雑所得（国税庁 R4 を参考）。事業・不動産は赤字（マイナス）の人も含む
    inc["income_business"] = np.where(rng.random(n) < 0.12, rng.normal(4_728_000, 3_000_000, n), 0.0)
    inc["income_property"] = np.where(rng.random(n) < 0.06, rng.normal(5_425_000, 3_500_000, n), 0.0)
    inc["income_dividend"] = _gen_rare(rng, n, 0.10, 200_000, 250_000).astype(float)
    inc["income_other"]    = _gen_rare(rng, n, 0.05, 100_000, 200_000).astype(float)

    # 公的年金等の収入（厚生労働省 R5概況の国民年金＋厚生年金の平均。保険会社の集計による）
    _pension_mu = np.select(
        [(age_arr >= 60) & (age_arr < 65),
         (age_arr >= 65) & (age_arr < 70),
         (age_arr >= 70) & (age_arr < 75),
         (age_arr >= 75) & (age_arr < 80),
         age_arr >= 80],
        [1_450_000, 2_480_000, 2_440_000, 2_470_000, 2_590_000],
        default=0,
    ).astype(float)
    inc["income_pension_gross"] = np.where(
        age_arr < 60, 0.0,
        np.maximum(0.0, rng.normal(_pension_mu, np.maximum(_pension_mu * 0.30, 1.0))),
    )
    # 年金の控除額は65歳を境に変わる
    inc["income_pension"] = compute_pension_income(inc["income_pension_gross"], age_arr).round(0).astype(int)

    # 農業・利子・業務の雑所得・総合譲渡・一時所得
    inc["income_farming"]       = _gen_rare(rng, n, 0.015, 500_000,   400_000)
    inc["income_interest"]      = _gen_rare(rng, n, 0.060, 30_000,    50_000)
    inc["income_misc_business"] = _gen_rare(rng, n, 0.040, 200_000,   300_000)
    inc["income_stcg"]          = _gen_rare(rng, n, 0.010, 500_000,   800_000)
    inc["income_ltcg"]          = _gen_rare(rng, n, 0.020, 800_000,   1_000_000)
    inc["income_occasional"]    = _gen_rare(rng, n, 0.010, 200_000,   300_000)

    # 分離課税の所得（繰越控除後の額なので0円以上）
    inc["sep_stcg_general"]    = _gen_rare(rng, n, 0.003, 1_000_000, 2_000_000)
    inc["sep_stcg_reduced"]    = _gen_rare(rng, n, 0.002, 800_000,   1_500_000)
    inc["sep_ltcg_general"]    = _gen_rare(rng, n, 0.015, 2_000_000, 3_000_000)
    inc["sep_ltcg_specific"]   = _gen_rare(rng, n, 0.008, 3_000_000, 5_000_000)
    inc["sep_ltcg_reduced"]    = _gen_rare(rng, n, 0.003, 1_500_000, 2_000_000)
    inc["sep_stock_general"]   = _gen_rare(rng, n, 0.015, 500_000,   800_000)
    inc["sep_stock_listed"]    = _gen_rare(rng, n, 0.060, 800_000,   1_500_000)
    inc["sep_dividend_listed"] = _gen_rare(rng, n, 0.040, 200_000,   400_000)
    inc["sep_futures"]         = _gen_rare(rng, n, 0.003, 300_000,   500_000)
    inc["sep_forestry"]        = _gen_rare(rng, n, 0.001, 2_000_000, 3_000_000)
    return inc


# ─── 関数の中の名前 → 出力の列名 ─────────────────────────────────────────────
# この順番で列を出力し、合計も足す。小数は足す順番で最後の桁が変わるため、順番を変えない

# 給与以外の所得
_INCOME_COLS = {
    "income_business"     : "事業所得_営業等",
    "income_farming"      : "事業所得_農業",
    "income_property"     : "不動産所得",
    "income_interest"     : "利子所得",
    "income_dividend"     : "配当所得",
    "income_pension"      : "雑所得_公的年金等",
    "income_misc_business": "雑所得_業務",
    "income_other"        : "雑所得_その他",
    "income_stcg"         : "総合短期譲渡所得",
    "income_ltcg"         : "総合長期譲渡所得",
    "income_occasional"   : "一時所得",
    "sep_stcg_general"    : "分離_短期譲渡一般",
    "sep_stcg_reduced"    : "分離_短期譲渡軽減",
    "sep_ltcg_general"    : "分離_長期譲渡一般",
    "sep_ltcg_specific"   : "分離_長期譲渡特定",
    "sep_ltcg_reduced"    : "分離_長期譲渡軽減",
    "sep_stock_general"   : "分離_一般株式譲渡",
    "sep_stock_listed"    : "分離_特定株式譲渡",
    "sep_dividend_listed" : "分離_上場株式配当",
    "sep_futures"         : "分離_先物取引",
    "sep_forestry"        : "分離_山林",
}

# 所得控除
_DEDUCTION_COLS = {
    "social_ins"     : "社会保険料控除",
    "small_biz"      : "小規模企業共済等掛金控除",
    "life_ins"       : "生命保険料控除",
    "earthquake"     : "地震保険料控除",
    "casualty"       : "雑損控除",
    "medical"        : "医療費控除",
    "disability"     : "障害者控除",
    "widow"          : "寡婦控除",
    "spouse"         : "配偶者控除",
    "spouse_special" : "配偶者特別控除",
    "dependent"      : "扶養控除",
    "basic"          : "基礎控除",
    "working_student": "勤労学生控除",
    "donation"       : "寄附金控除",
}
# 03・05 が使う config の DEDUCTION_COLS と、同じ並びであることを確かめる
assert list(_DEDUCTION_COLS.values()) == DEDUCTION_COLS, "_DEDUCTION_COLS と config の DEDUCTION_COLS の並びが違う"

# 税額控除
_TAX_CREDIT_COLS = {
    "housing"       : "住宅借入金特別控除",
    "furusato"      : "寄附金税額控除",
    "adjustment"    : "調整控除",
    "dividend"      : "配当控除",
    "foreign"       : "外国税額控除",
    "dividend_split": "配当割額・株式等譲渡所得割額の控除",
}

# 寄附金控除を確定申告で受ける人の割合（国税庁 R4）。ワンストップ特例の人は含まない
_DONATION_RATE = 0.20

# 給与収入に対する社会保険料の本人負担の割合（健康保険・厚生年金・雇用保険などの近似）。
# 05 が翌年の見積もりに使う config の SOCIAL_INS_RATE_FORECAST と、同じ値にしてある
_SOCIAL_INS_RATE = 0.14


def _sum_incomes(salary_income: np.ndarray, inc: dict) -> np.ndarray:
    """総所得金額等 = 給与所得 + 給与以外の所得"""
    total = salary_income
    for key in _INCOME_COLS:
        total = total + inc[key]
    return total


def _sum_deductions(ded: dict):
    """所得控除の合計"""
    total = 0
    for key in _DEDUCTION_COLS:
        total = total + ded[key]
    return total


def _gen_deductions(rng, n, age_arr, income_total, salary_gross):
    """所得控除を作り、（控除額の dict, 扶養人数, 配偶者の有無）を返す（基準年・新規流入者で共通）"""
    has_spouse         = rng.random(n) < 0.20
    has_spouse_special = (~has_spouse) & (rng.random(n) < 0.04)
    n_dependent        = rng.integers(0, 4, size=n)

    ded = {}
    ded["spouse"]         = np.where(has_spouse, 330_000, 0).astype(int)
    ded["spouse_special"] = _spouse_special_deduction(has_spouse_special)
    ded["dependent"]      = (n_dependent * 330_000).astype(int)

    ded["social_ins"] = (salary_gross * _SOCIAL_INS_RATE).round(0).astype(int)

    # 小規模企業共済等掛金・生命保険料・地震保険料の適用率は、国税庁 R4 標本調査の申告者の割合
    ded["small_biz"] = np.where(
        rng.random(n) < 0.13,
        rng.integers(100_000, 840_001, size=n), 0,
    ).astype(int)
    ded["life_ins"] = np.where(
        rng.random(n) < 0.79,
        rng.integers(10_000, _LIFE_INS_UPPER + 1, size=n), 0,
    ).astype(int)
    ded["earthquake"] = np.where(
        rng.random(n) < 0.38,
        rng.integers(5_000, _EARTHQUAKE_INS_UPPER + 1, size=n), 0,
    ).astype(int)

    # 雑損控除（災害・盗難など）
    ded["casualty"] = np.where(
        rng.random(n) < 0.001,
        rng.integers(100_000, 2_000_001, size=n), 0,
    ).astype(int)

    # 医療費控除。年齢別の医療費の割合（厚生労働省）に合わせ、全体の適用率が約29%（国税庁）になるよう決めた
    medical_probs = np.select(
        [age_arr < 45, age_arr < 65],
        [0.15, 0.19],
        default=0.52,
    )
    ded["medical"] = np.where(
        rng.random(n) < medical_probs,
        rng.integers(50_000, 500_000, size=n), 0,
    ).astype(int)

    ded["disability"] = np.where(rng.random(n) < 0.05, _DISABILITY_AMOUNT, 0).astype(int)

    # 寡婦・ひとり親控除
    ded["widow"] = np.where(rng.random(n) < 0.04, _WIDOW_AMOUNT, 0).astype(int)

    # 勤労学生控除（25歳未満）
    ded["working_student"] = np.where(
        (age_arr < 25) & (rng.random(n) < 0.05), 260_000, 0
    ).astype(int)

    ded["donation"] = np.where(
        rng.random(n) < _DONATION_RATE,
        rng.integers(10_000, 200_001, size=n), 0,
    ).astype(int)

    ded["basic"] = compute_basic_deduction(income_total).round(0).astype(int)
    return ded, n_dependent, has_spouse


def _gen_housing_credit(rng, age_groups: np.ndarray, year: int) -> np.ndarray:
    """住宅借入金特別控除を、年齢区分別の適用率と年度の上限で作る（基準年・新規流入者で共通）"""
    n     = len(age_groups)
    probs = np.array([HOUSING_PROB_BY_AGE.get(ag, 0.0) for ag in age_groups])
    return np.where(
        rng.random(n) < probs,
        rng.integers(50_000, get_housing_credit_upper(year) + 1, size=n), 0,
    ).astype(int)


def _furusato_credit(taxable: np.ndarray) -> np.ndarray:
    """ふるさと納税の寄附金税額控除を、課税標準額から見積もる"""
    return estimate_furusato_resident_deduction(
        taxable,
        donation_rate=FURUSATO_PARAMS["donation_rate"],
        one_stop_ratio=FURUSATO_PARAMS["one_stop_ratio"],
    ).astype(int)


def _tax_credits(taxable, dividend, stock_listed, dividend_listed) -> dict:
    """調整控除・配当控除・配当割額等の控除"""
    return {
        # 所得税との人的控除の差を補う控除。ダミーでは課税者に一律2,500円とする
        "adjustment"    : np.where(taxable > 0, 2_500, 0).astype(int),
        # 総合課税の配当所得の2.8%
        "dividend"      : (dividend * 0.028).round(0).astype(int),
        # 源泉徴収済みの住民税5%
        "dividend_split": ((stock_listed + dividend_listed) * 0.05).round(0).astype(int),
    }


def _compute_tax(taxable, credits: dict, income_total, n_dependent, has_spouse) -> np.ndarray:
    """年税額 = max(課税標準額×10% − 税額控除, 0) + 均等割5,300円（非課税の人は0円）"""
    # 均等割はダミーデータの設定。予測で使う税制の値は tax_reform.py の表にある
    tax = (
        np.maximum(
            taxable * 0.10
            - credits["housing"]
            - credits["furusato"]
            - credits["adjustment"]
            - credits["dividend"]
            - credits["dividend_split"],
            0,
        ) + 5_300
    ).round(0).astype(int)
    is_non_taxable = compute_non_taxable_flag(income_total, n_dependent, has_spouse)
    return np.where(is_non_taxable, 0, tax).astype(int)


def _split_tax(tax: np.ndarray) -> dict:
    """年税額を内訳に分ける（データ確認用。03 で除く）

    市町村: 均等割3,500円＋所得割6%、都道府県: 均等割1,800円（大阪府の額）＋所得割4%
    """
    itp = np.maximum(tax - 5_300, 0).astype(float)
    nz  = tax > 0
    return {
        "市町村_均等割"  : np.where(nz, 3_500, 0).astype(int),
        "市町村_所得割"  : (itp * 0.6).round(0).astype(int),
        "都道府県_均等割": np.where(nz, 1_800, 0).astype(int),
        "都道府県_所得割": (itp * 0.4).round(0).astype(int),
    }


def _to_int(values) -> np.ndarray:
    """四捨五入して整数にする"""
    return np.asarray(values).round(0).astype(int)


def _build_person_df(ids, year, gender, ages, age_groups, salary_gross, salary_income,
                     inc: dict, ded: dict, n_dependent, taxable, credits: dict, tax, collection) -> pd.DataFrame:
    """1年分のデータを、出力の列の順番で組み立てる（基準年・新規流入者で共通）"""
    cols = {
        "仮ID"    : ids,
        "年度"    : year,
        "性別"    : gender,
        "年齢"    : ages,
        "年齢区分": age_groups,
        "給与収入"        : _to_int(salary_gross),
        "雑収入_公的年金等": _to_int(inc["income_pension_gross"]),
        "給与所得": _to_int(salary_income),
    }
    cols.update({col: _to_int(inc[key]) for key, col in _INCOME_COLS.items()})
    cols.update({col: _to_int(ded[key]) for key, col in _DEDUCTION_COLS.items()})
    cols["扶養人数"]   = n_dependent
    cols["課税標準額"] = _to_int(taxable)
    cols.update({col: _to_int(credits[key]) for key, col in _TAX_CREDIT_COLS.items()})
    cols["年税額"]   = _to_int(tax)
    cols["徴収区分"] = collection
    cols.update(_split_tax(tax))
    cols["控除不足額"] = 0
    return pd.DataFrame(cols)


def generate_dummy(n_per_year: int = N_PER_YEAR, years: list = None) -> pd.DataFrame:
    """最初の年（基準年）のデータを作り、翌年からは継続者を更新して新規流入者を加える"""
    if years is None:
        years = TRAIN_YEARS + [TEST_YEAR]

    rng = np.random.default_rng(RANDOM_SEED)
    all_dfs = []

    # ── 基準年: 年齢・性別 ──────────────────────────────────────────────────────
    age_arr       = _generate_ages(rng, n_per_year)
    age_group_arr = _age_to_group(age_arr)
    gender        = rng.choice([0, 1], size=n_per_year, p=GENDER_RATIO)  # 0=男性, 1=女性

    # ── 基準年: 収入・所得 ──────────────────────────────────────────────────────
    # 給与収入の平均（万円）: 国税庁 R6 第14図の年齢階層別・男女別の平均給与
    _age_sal_conds = [
        age_arr < 25,
        (age_arr >= 25) & (age_arr < 30),
        (age_arr >= 30) & (age_arr < 35),
        (age_arr >= 35) & (age_arr < 40),
        (age_arr >= 40) & (age_arr < 45),
        (age_arr >= 45) & (age_arr < 50),
        (age_arr >= 50) & (age_arr < 55),
        (age_arr >= 55) & (age_arr < 60),
        (age_arr >= 60) & (age_arr < 65),
        (age_arr >= 65) & (age_arr < 70),
        age_arr >= 70,
    ]
    _sal_mu = np.where(
        gender == 0,
        np.select(_age_sal_conds, [295, 438, 512, 574, 630, 663, 709, 735, 604, 472, 587], default=438) * 10_000,
        np.select(_age_sal_conds, [258, 370, 362, 351, 359, 369, 363, 356, 294, 240, 209], default=370) * 10_000,
    ).astype(float)

    # 給与がある人の割合: 国税庁 民間給与実態統計調査の年齢階層別の給与所得者数 ÷ 年齢階層別の総人口
    _sal_prob = np.select(
        [age_arr < 25, age_arr < 60, age_arr < 65, age_arr < 75],
        [0.40, 0.70, 0.60, 0.36],
        default=0.20,
    )
    income_salary_gross = np.where(
        rng.random(n_per_year) < _sal_prob,
        np.maximum(0, rng.normal(_sal_mu, _sal_mu * 0.40)),
        0,
    )

    inc = _gen_non_salary_incomes(rng, n_per_year, age_arr)
    income_salary  = compute_salary_income(income_salary_gross, year=years[0])

    n = n_per_year

    income_total = _sum_incomes(income_salary, inc)

    # ── 基準年: 控除・税額 ──────────────────────────────────────────────────────
    ded, n_dependent, has_spouse = _gen_deductions(rng, n, age_arr, income_total, income_salary_gross)
    taxable_inc = (income_total - _sum_deductions(ded)).clip(0)

    credits = {
        "housing" : _gen_housing_credit(rng, age_group_arr, years[0]),
        "furusato": _furusato_credit(taxable_inc),
        "foreign" : np.zeros(n, dtype=int),   # ダミーでは0円とする
        **_tax_credits(taxable_inc, inc["income_dividend"], inc["sep_stock_listed"], inc["sep_dividend_listed"]),
    }

    tax_amount = _compute_tax(taxable_inc, credits, income_total, n_dependent, has_spouse.astype(int))

    collection = rng.choice([1, 2], size=n, p=[0.80, 0.20])
    base_df = _build_person_df(
        np.arange(1, n + 1), years[0], gender, age_arr, age_group_arr,
        income_salary_gross, income_salary, inc, ded, n_dependent, taxable_inc, credits, tax_amount, collection,
    )
    all_dfs.append(base_df)

    current_df = base_df.copy()

    for yr in years[1:]:
        # ── 継続者: 一部が転出し、残りは1歳上がる ───────────────────────────────
        n_leave   = int(n_per_year * TURNOVER_RATE)
        leave_idx = rng.choice(current_df.index, size=n_leave, replace=False)
        stay_df   = current_df.drop(leave_idx).copy()
        stay_df["年度"]      = yr
        stay_df["年齢"]       = stay_df["年齢"] + 1
        stay_df["年齢区分"] = _age_to_group(stay_df["年齢"].values)

        # 収入の前年比（年度別の上昇率を使わないときと、給与・年金以外は +0.5%）
        sal_trend   = SALARY_GROWTH_RATES.get(yr, 1.005) if APPLY_WAGE_GROWTH else 1.005
        pen_trend   = PENSION_GROWTH_RATES.get(yr, 1.005) if APPLY_WAGE_GROWTH else 1.005
        other_trend = 1.005
        noise = rng.normal(1.0, 0.03, size=len(stay_df))

        stay_df["給与収入"] = (
            stay_df["給与収入"] * sal_trend * noise
        ).clip(0).round(0).astype(int)
        stay_df["給与所得"] = (
            compute_salary_income(stay_df["給与収入"].values, year=yr)
        ).round(0).astype(int)

        stay_df["雑収入_公的年金等"] = (
            stay_df["雑収入_公的年金等"] * pen_trend * noise
        ).clip(0).round(0).astype(int)
        stay_df["事業所得_農業"] = (stay_df["事業所得_農業"] * other_trend * noise).clip(0).round(0).astype(int)
        for col in ["事業所得_営業等", "不動産所得"]:
            stay_df[col] = (stay_df[col] * other_trend * noise).round(0).astype(int)

        stay_df["雑所得_公的年金等"] = compute_pension_income(
            stay_df["雑収入_公的年金等"].values, stay_df["年齢"].values
        ).round(0).astype(int)

        # 毎年8%の人の扶養人数が変わる
        change_dep = rng.random(len(stay_df)) < 0.08
        stay_df.loc[change_dep, "扶養控除"] = (
            rng.integers(0, 4, size=change_dep.sum()) * 330_000
        )
        stay_df.loc[change_dep, "扶養人数"] = (
            stay_df.loc[change_dep, "扶養控除"] // 330_000
        )

        # 変わった収入から、所得控除・税額控除・税額を計算し直す
        inc_cols = [c for c in ALL_INCOME_COLS if c in stay_df.columns]
        total_inc_s = stay_df[inc_cols].sum(axis=1)

        stay_df["社会保険料控除"] = (
            stay_df["給与収入"] * _SOCIAL_INS_RATE
        ).round(0).astype(int)
        stay_df["基礎控除"] = (
            compute_basic_deduction(total_inc_s.values)
        ).round(0).astype(int)

        total_dec_s = _sum_deductions({key: stay_df[col] for key, col in _DEDUCTION_COLS.items()})
        stay_df["課税標準額"] = (total_inc_s - total_dec_s).clip(0).round(0).astype(int)

        # 住宅ローン控除は、毎年一部の人が終わる
        keep_housing = rng.random(len(stay_df)) >= HOUSING_PARAMS["annual_exit_rate"]
        stay_df["住宅借入金特別控除"] = np.where(
            keep_housing, stay_df["住宅借入金特別控除"].values, 0
        ).astype(int)

        stay_df["寄附金税額控除"] = _furusato_credit(stay_df["課税標準額"].values)

        stay_taxable = stay_df["課税標準額"].values
        stay_credits = _tax_credits(
            stay_taxable, stay_df["配当所得"].values,
            stay_df["分離_特定株式譲渡"].values, stay_df["分離_上場株式配当"].values,
        )
        for key, value in stay_credits.items():
            stay_df[_TAX_CREDIT_COLS[key]] = value
        stay_credits["housing"]  = stay_df["住宅借入金特別控除"].values
        stay_credits["furusato"] = stay_df["寄附金税額控除"].values

        stay_df["年税額"] = _compute_tax(
            stay_taxable, stay_credits, total_inc_s.values,
            stay_df["扶養人数"].values, (stay_df["配偶者控除"].values > 0).astype(int),
        )

        for col, value in _split_tax(stay_df["年税額"].values).items():
            stay_df[col] = value
        stay_df["控除不足額"]      = 0

        # ── 新規流入者: その年の人口になるように加える ──────────────────────────
        target_n  = round(n_per_year * POPULATION_GROWTH_RATES.get(yr, 1.0))
        n_new     = max(0, target_n - len(stay_df))

        new_ids        = np.arange(current_df["仮ID"].max() + 1,
                                   current_df["仮ID"].max() + n_new + 1)
        new_age_arr    = _generate_ages(rng, n_new)
        new_age_groups = _age_to_group(new_age_arr)
        # 給与は年齢・性別によらない平均で作り、基準年からの上昇率を掛ける
        _sal_base = 3_200_000 * _cumulative_factor(SALARY_GROWTH_RATES, yr)
        _sal_std  = 1_300_000 * _cumulative_factor(SALARY_GROWTH_RATES, yr)
        new_sal_gross  = np.maximum(0, rng.normal(_sal_base, _sal_std, n_new))
        new_sal_net    = compute_salary_income(new_sal_gross, year=yr)
        new_inc   = _gen_non_salary_incomes(rng, n_new, new_age_arr)
        new_total = _sum_incomes(new_sal_net, new_inc)
        new_ded, new_dep_n, new_has_spouse = _gen_deductions(rng, n_new, new_age_arr, new_total, new_sal_gross)
        new_taxable = (new_total - _sum_deductions(new_ded)).clip(0)
        new_credits = {
            "housing" : _gen_housing_credit(rng, new_age_groups, yr),
            "furusato": _furusato_credit(new_taxable),
            "foreign" : np.zeros(n_new, dtype=int),
            **_tax_credits(new_taxable, new_inc["income_dividend"],
                           new_inc["sep_stock_listed"], new_inc["sep_dividend_listed"]),
        }
        new_tax = _compute_tax(new_taxable, new_credits, new_total, new_dep_n, new_has_spouse.astype(int))

        # 乱数を引く順番を変えると、同じシードでも以降のデータが変わる
        new_gender     = rng.choice([0, 1], size=n_new, p=GENDER_RATIO)
        new_collection = rng.choice([1, 2], size=n_new, p=[0.80, 0.20])
        new_df = _build_person_df(
            new_ids, yr, new_gender, new_age_arr, new_age_groups,
            new_sal_gross, new_sal_net, new_inc, new_ded, new_dep_n, new_taxable, new_credits, new_tax, new_collection,
        )

        year_df = pd.concat([stay_df, new_df], ignore_index=True)
        all_dfs.append(year_df)
        current_df = year_df.copy()
        print(f"  {yr}年: {len(year_df):,} 件生成")

    return pd.concat(all_dfs, ignore_index=True)


def main():
    """ダミーデータを作り、年度別の件数と税額を表示して保存する"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=N_PER_YEAR,
                        help=f"1年あたりのレコード数（デフォルト: {N_PER_YEAR:,}）")
    args = parser.parse_args()

    os.makedirs("data", exist_ok=True)
    all_years = TRAIN_YEARS + [TEST_YEAR]
    print(f"=== 01: ダミーデータ生成（{all_years[0]}〜{all_years[-1]}年） ===\n")
    print(f"  1年あたり {args.n:,} 件 × {len(all_years)} 年分\n")

    print(f"{all_years[0]}年: 基準年生成中...")
    df = generate_dummy(n_per_year=args.n, years=all_years)

    print(f"\n生成完了: 合計 {len(df):,} 件")
    print("\n── 年度別サマリー ──")
    print(df.groupby("年度")["年税額"].agg(
        件数="count",
        税額合計_億円=lambda x: round(x.sum() / 1e8, 2),
        一人あたり平均_万円=lambda x: round(x.mean() / 1e4, 1),
    ).to_string())

    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"\n→ {OUTPUT_PATH} に保存")
    print("\n次: python 03_feature_eng.py")


if __name__ == "__main__":
    main()
