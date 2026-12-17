"""
01_generate_dummy.py
====================
個人住民税予測モデル - Step1: ダミーデータ生成

確定申告書第1表の項目を基準に、現実に近い個人住民税レコードを生成する。
実データがある場合は 00_CsvCreate_SQL の手順でcsvを作成し、03_feature_eng.py から開始する。

【実行方法】
  ※ 02_src_py/ の中で実行する例。プロジェクトルートからは uv run python 02_src_py/01_generate_dummy.py でも実行できる。
  uv run python 01_generate_dummy.py
  uv run python 01_generate_dummy.py --n 50000    # 1年あたり5万件に変更したい場合
  
【import】
  config.py（人口統計・所得分布・控除上限等のパラメータ）
  tax_reform.py（所得控除・課税所得計算関数）

【export】
  data/01out_individual_raw.csv  ← 03_feature_eng.py にて import
"""
import argparse
import os
import numpy as np
import pandas as pd

# data/ 等の相対パスはカレントディレクトリ基準のため、02_src_py/ の中から実行した場合は
# プロジェクトルートへ戻す（2026-09-17追加）。ルートから実行した場合は何もしない。
# import は sys.path（スクリプトの置き場所）を見るため、chdir しても config / tax_reform は読める。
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
    AGE_GROUPS, AGE_WEIGHTS, AGE_RANGE_BY_GROUP,
    HOUSING_PARAMS, HOUSING_PROB_BY_AGE,
    FURUSATO_PARAMS, RAW_DATA_PATH,
    TRAIN_YEARS, TEST_YEAR, ALL_INCOME_COLS,
    APPLY_WAGE_GROWTH, SALARY_GROWTH_RATES, PENSION_GROWTH_RATES,
)

OUTPUT_PATH = RAW_DATA_PATH

# ─── 住民税の所得控除上限（所得税より低い） ──────────────────────────────────
_LIFE_INS_UPPER       = 70_000   # 生命保険料控除（住民税）
_EARTHQUAKE_INS_UPPER = 25_000   # 地震保険料控除（住民税）
_DISABILITY_AMOUNT    = 260_000  # 障害者控除（普通）
_WIDOW_AMOUNT         = 260_000  # 寡婦控除


def _generate_ages(rng: np.random.Generator, n: int) -> np.ndarray:
    """AGE_GROUPS/AGE_WEIGHTS の分布に従って実年齢（整数）を生成する。"""
    group_idx = rng.choice(len(AGE_GROUPS), size=n, p=AGE_WEIGHTS)
    ages = np.zeros(n, dtype=int)
    for gi, g in enumerate(AGE_GROUPS):
        lo, hi = AGE_RANGE_BY_GROUP[g]
        mask = group_idx == gi
        if mask.any():
            ages[mask] = rng.integers(lo, hi + 1, size=mask.sum())
    return ages


def _age_to_group(ages: np.ndarray) -> np.ndarray:
    """実年齢の配列から年齢区分ラベル（'20-24' 等）の配列を返す。"""
    ages = np.asarray(ages)
    conditions = [
        ages < 25, ages < 30, ages < 35, ages < 40, ages < 45,
        ages < 50, ages < 55, ages < 60, ages < 65, ages < 70,
        ages < 75, ages < 80, ages < 85, ages < 90,
    ]
    choices = [
        "20-24", "25-29", "30-34", "35-39", "40-44",
        "45-49", "50-54", "55-59", "60-64", "65-69",
        "70-74", "75-79", "80-84", "85-89",
    ]
    return np.select(conditions, choices, default="90over")


def _spouse_special_deduction(has_spouse_special: np.ndarray) -> np.ndarray:
    """
    配偶者特別控除（住民税）を段階計算する。
    配偶者の合計所得 48万〜133万円の場合に適用。
    ここではダミーとして has_spouse_special=1 の人に一律 33万円を付与する。
    実データでは配偶者所得に応じた段階額を使用すること。
    """
    return np.where(has_spouse_special, 330_000, 0).astype(int)


def _gen_rare(rng, n, prob, mean, std):
    # 低確率で発生するベクトル化所得生成の共通処理。非負に丸める。
    return np.where(
        rng.random(n) < prob,
        np.abs(rng.normal(mean, std, n)).round(0),
        0,
    ).astype(int)


def _cumulative_factor(rates: dict, year: int) -> float:
    """基準年(rates辞書の最小年)から year までの累積成長率を返す。
    APPLY_WAGE_GROWTH=False のときは常に 1.0。"""
    if not APPLY_WAGE_GROWTH:
        return 1.0
    base = min(rates.keys())
    f = 1.0
    for y in range(base + 1, year + 1):
        f *= rates.get(y, 1.0)
    return f


def _gen_non_salary_incomes(rng, n, age_arr):
    """給与以外の所得を生成して dict で返す（初年度・新規加入者で共通。分布・確率は従来の初年度と同じ）。

    2026-09-13 関数化: 従来は初年度のみこの分布で生成し、新規加入者は全て0円固定だった。
    """
    inc = {}
    # 事業・不動産・配当・雑所得（年齢非依存、国税庁R4参考）
    # 2026-09-13修正: rng.normal に size を指定。未指定だと乱数が1つしか引かれず、保有者全員が同額になっていた
    inc["income_business"] = np.where(rng.random(n) < 0.12, rng.normal(4_728_000, 3_000_000, n), 0.0)
    inc["income_property"] = np.where(rng.random(n) < 0.06, rng.normal(5_425_000, 3_500_000, n), 0.0)
    # 事業所得・不動産所得は正規分布のためマイナス（赤字＝損失）の人も生成されるが、損失を表すものとして許容する（2026-09-13 判断）
    inc["income_dividend"] = _gen_rare(rng, n, 0.10, 200_000, 250_000).astype(float)
    inc["income_other"]    = _gen_rare(rng, n, 0.05, 100_000, 200_000).astype(float)

    # ── 公的年金等収入（厚生労働省R5概況: 国民年金平均＋厚生年金平均の合計。1万円単位）
    # 保険会社の集計結果より設定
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
    # 年金所得を収入から計算（65歳境界で控除額の計算式が変わる）
    inc["income_pension"] = compute_pension_income(inc["income_pension_gross"], age_arr).round(0).astype(int)

    # 農業・利子・業務雑所得・総合譲渡・一時所得（低頻度。ベクトル化生成）
    inc["income_farming"]       = _gen_rare(rng, n, 0.015, 500_000,   400_000)
    inc["income_interest"]      = _gen_rare(rng, n, 0.060, 30_000,    50_000)
    inc["income_misc_business"] = _gen_rare(rng, n, 0.040, 200_000,   300_000)
    inc["income_stcg"]          = _gen_rare(rng, n, 0.010, 500_000,   800_000)
    inc["income_ltcg"]          = _gen_rare(rng, n, 0.020, 800_000,   1_000_000)
    inc["income_occasional"]    = _gen_rare(rng, n, 0.010, 200_000,   300_000)

    # 分離課税所得（繰越控除後のため非負。高所得層中心で低確率）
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

# ─── 列名の対応（generate_dummy の中の名前 → 出力の列名。2026-12-17追加） ──────────────
# 基準年・新規流入者の DataFrame の組み立て（_build_person_df）と、合計の計算で共通に使う。
# 並びは出力の列の順番で、合計を足す順番でもある（小数は足す順番で最後の桁が変わることがあるため、順番を変えない）。

## 所得（給与所得を除く）: _gen_non_salary_incomes の key → 列名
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

## 所得控除: _gen_deductions の key → 列名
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

## 税額控除: key → 列名
_TAX_CREDIT_COLS = {
    "housing"       : "住宅借入金特別控除",
    "furusato"      : "寄附金税額控除",
    "adjustment"    : "調整控除",
    "dividend"      : "配当控除",
    "foreign"       : "外国税額控除",
    "dividend_split": "配当割額・株式等譲渡所得割額の控除",
}

# 寄附金控除（所得控除分）の適用率: 確定申告経由のふるさと納税等。ワンストップ特例者は対象外
# 全ドナー率 = 確定申告率(NTA R4=0.20) / (1 - one_stop_ratio) ≈ 0.47 のうち、
# 確定申告分 = 全ドナー率 × (1 - one_stop_ratio) なので 0.20 に戻る（NTA観測値と一致）
_DONATION_RATE = 0.20


def _sum_incomes(salary_income: np.ndarray, inc: dict) -> np.ndarray:
    """総所得金額等 = 給与所得 + 給与以外の所得（_INCOME_COLS の順番で足す。基準年・新規流入者で共通。2026-12-17追加）"""
    total = salary_income
    for key in _INCOME_COLS:
        total = total + inc[key]
    return total


def _sum_deductions(ded: dict):
    """所得控除の合計（_DEDUCTION_COLS の順番で足す。基準年・継続者・新規流入者で共通。2026-12-17追加）"""
    total = 0
    for key in _DEDUCTION_COLS:
        total = total + ded[key]
    return total


def _gen_deductions(rng, n, age_arr, income_total, salary_gross):
    """基準年の所得控除を生成する（2026-12-17 関数化。乱数を引く順番は関数化の前と同じ）。

    戻り値: (_DEDUCTION_COLS の key ごとの控除額の dict, 扶養人数, 配偶者の有無)
    """
    has_spouse         = rng.random(n) < 0.20
    has_spouse_special = (~has_spouse) & (rng.random(n) < 0.04)
    n_dependent        = rng.integers(0, 4, size=n)

    ded = {}
    ded["spouse"]         = np.where(has_spouse, 330_000, 0).astype(int)
    ded["spouse_special"] = _spouse_special_deduction(has_spouse_special)
    ded["dependent"]      = (n_dependent * 330_000).astype(int)

    # 社会保険料控除: 給与収入の17%（実務近似）
    # 財務省国民負担率（2026年度）より設定
    ded["social_ins"] = (salary_gross * 0.176).round(0).astype(int)

    # 小規模企業共済等掛金控除（国税庁R4標本調査: 申告者の13%が適用）
    ded["small_biz"] = np.where(
        rng.random(n) < 0.13,
        rng.integers(100_000, 840_001, size=n), 0,
    ).astype(int)

    # 生命保険料控除（国税庁R4標本調査: 申告者の79%が適用）
    ded["life_ins"] = np.where(
        rng.random(n) < 0.79,
        rng.integers(10_000, _LIFE_INS_UPPER + 1, size=n), 0,
    ).astype(int)

    # 地震保険料控除（国税庁R4標本調査: 申告者の38%が適用）
    ded["earthquake"] = np.where(
        rng.random(n) < 0.38,
        rng.integers(5_000, _EARTHQUAKE_INS_UPPER + 1, size=n), 0,
    ).astype(int)

    # 雑損控除（災害・盗難等。非常に稀）
    ded["casualty"] = np.where(
        rng.random(n) < 0.001,
        rng.integers(100_000, 2_000_001, size=n), 0,
    ).astype(int)

    # 医療費控除（家族分も申告可能。厚生労働省: 年齢別医療費支出割合 × 全体適用率0.29（国税庁）より逆算）
    # 支出割合 44以下:17.9% / 45-64:22.0% / 65以上:60.1% を人口ウェイトで全体0.29に整合
    medical_probs = np.select(
        [age_arr < 45, age_arr < 65],
        [0.15, 0.19],
        default=0.52, # 65歳以上
    )
    ded["medical"] = np.where(
        rng.random(n) < medical_probs,
        rng.integers(50_000, 500_000, size=n), 0,
    ).astype(int)

    # 障害者控除
    ded["disability"] = np.where(rng.random(n) < 0.05, _DISABILITY_AMOUNT, 0).astype(int)

    # 寡婦・ひとり親控除（合計0.04）
    ded["widow"] = np.where(rng.random(n) < 0.04, _WIDOW_AMOUNT, 0).astype(int)

    # 勤労学生控除（25歳未満の学生。26万円固定）
    ded["working_student"] = np.where(
        (age_arr < 25) & (rng.random(n) < 0.05), 260_000, 0
    ).astype(int)

    # 寄附金控除（所得控除分）。適用率は _DONATION_RATE の説明を参照
    ded["donation"] = np.where(
        rng.random(n) < _DONATION_RATE,
        rng.integers(10_000, 200_001, size=n), 0,
    ).astype(int)

    # 基礎控除
    ded["basic"] = compute_basic_deduction(income_total).round(0).astype(int)
    return ded, n_dependent, has_spouse


def _gen_housing_credit(rng, age_groups: np.ndarray, year: int) -> np.ndarray:
    """住宅借入金特別控除（税額控除）を、年齢区分別の適用確率と、その年度の上限で生成する（基準年・新規流入者で共通。2026-12-17追加）"""
    n     = len(age_groups)
    probs = np.array([HOUSING_PROB_BY_AGE.get(ag, 0.0) for ag in age_groups])
    return np.where(
        rng.random(n) < probs,
        rng.integers(50_000, get_housing_credit_upper(year) + 1, size=n), 0,
    ).astype(int)


def _furusato_credit(taxable: np.ndarray) -> np.ndarray:
    """寄附金税額控除（ふるさと納税の住民税分）を課税標準額から推計する（基準年・継続者・新規流入者で共通。2026-12-17追加）"""
    return estimate_furusato_resident_deduction(
        taxable,
        donation_rate=FURUSATO_PARAMS["donation_rate"],
        one_stop_ratio=FURUSATO_PARAMS["one_stop_ratio"],
    ).astype(int)


def _tax_credits(taxable, dividend, stock_listed, dividend_listed) -> dict:
    """調整控除・配当控除・配当割額等の控除を計算する（基準年・継続者・新規流入者で共通。2026-12-17追加）"""
    return {
        # 調整控除（住民税・所得税の人的控除差を補正。簡略化: 課税者一律2,500円）
        "adjustment"    : np.where(taxable > 0, 2_500, 0).astype(int),
        # 配当控除（総合課税の配当所得に対して2.8%）
        "dividend"      : (dividend * 0.028).round(0).astype(int),
        # 配当割額・株式等譲渡所得割額の控除（源泉徴収済み5%相当）
        "dividend_split": ((stock_listed + dividend_listed) * 0.05).round(0).astype(int),
    }


def _compute_tax(taxable, credits: dict, income_total, n_dependent, has_spouse) -> np.ndarray:
    """年税額 = max(課税標準額×10% − 税額控除の合計, 0) + 均等割5,300円。非課税の人は0円（基準年・継続者・新規流入者で共通。2026-12-17追加）

    均等割 5,300円などの値は、ダミーの世界を作る設定として 01 に置いている（tax_reform の表には移さない）。
    """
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
    """年税額を市町村・都道府県の均等割・所得割に分ける（EDA用の内訳列。03でdrop。2026-12-17追加）
    市町村: 均等割3,500円 + 所得割6%、都道府県: 均等割1,800円 + 所得割4% ※1,800円については大阪府で設定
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
    return np.asarray(values).round(0).astype(int)


def _build_person_df(ids, year, gender, ages, age_groups, salary_gross, salary_income,
                     inc: dict, ded: dict, n_dependent, taxable, credits: dict, tax, collection) -> pd.DataFrame:
    """1年分の人の DataFrame を、出力の列の順番で組み立てる（基準年・新規流入者で共通。2026-12-17追加）"""
    cols = {
        "仮ID"    : ids,
        "年度"    : year,
        "性別"    : gender,
        "年齢"    : ages,
        "年齢区分": age_groups,
        # 収入
        "給与収入"        : _to_int(salary_gross),
        "雑収入_公的年金等": _to_int(inc["income_pension_gross"]),
        # 所得
        "給与所得": _to_int(salary_income),
    }
    cols.update({col: _to_int(inc[key]) for key, col in _INCOME_COLS.items()})        # 所得・分離課税所得
    cols.update({col: _to_int(ded[key]) for key, col in _DEDUCTION_COLS.items()})     # 所得控除
    cols["扶養人数"]   = n_dependent
    cols["課税標準額"] = _to_int(taxable)                                              # 課税所得
    cols.update({col: _to_int(credits[key]) for key, col in _TAX_CREDIT_COLS.items()})  # 税額控除
    cols["年税額"]   = _to_int(tax)
    cols["徴収区分"] = collection
    cols.update(_split_tax(tax))                                                      # EDA用内訳（モデルでは03でdrop）
    cols["控除不足額"] = 0
    return pd.DataFrame(cols)


def generate_dummy(n_per_year: int = N_PER_YEAR, years: list = None) -> pd.DataFrame:
    """実データに近い個人住民税レコードを確定申告書第1表の列構成で生成する。"""
    if years is None:
        years = TRAIN_YEARS + [TEST_YEAR]

    rng = np.random.default_rng(RANDOM_SEED)
    all_dfs = []

    # 実年齢（整数）を生成し、年齢区分ラベルを派生させる
    age_arr       = _generate_ages(rng, n_per_year)
    age_group_arr = _age_to_group(age_arr)
    gender        = rng.choice([0, 1], size=n_per_year, p=GENDER_RATIO)  # 0=男性, 1=女性

    # ── 収入の生成（全ベクトル化）────────────────────────────────────────────────

    # 給与収入（国税庁R6 第14図: 年齢階層別・男女別平均給与、万円→円）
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

    # 年齢割合は国税庁：民間給与の実態調査結果の「年齢階層別の給与所得者数」/　年齢階層別総人口　で分布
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

    # 給与以外の所得（2026-09-13: 新規加入者と共通の関数で生成。分布・確率は従来どおり）
    inc = _gen_non_salary_incomes(rng, n_per_year, age_arr)

    # 給与所得を収入から計算
    income_salary  = compute_salary_income(income_salary_gross, year=years[0])

    n = n_per_year

    income_total = _sum_incomes(income_salary, inc)

    # ── 所得控除の生成 ──────────────────────────────────────────────────────────
    ded, n_dependent, has_spouse = _gen_deductions(rng, n, age_arr, income_total, income_salary_gross)
    taxable_inc = (income_total - _sum_deductions(ded)).clip(0)

    # ── 税額控除の生成 ──────────────────────────────────────────────────────────
    credits = {
        "housing" : _gen_housing_credit(rng, age_group_arr, years[0]),
        "furusato": _furusato_credit(taxable_inc),
        "foreign" : np.zeros(n, dtype=int),   # 外国税額控除（ダミーでは0）
        **_tax_credits(taxable_inc, inc["income_dividend"], inc["sep_stock_listed"], inc["sep_dividend_listed"]),
    }

    # 税額 = max(課税所得×10% − 税額控除合計, 0) + 均等割（非課税者は0）
    tax_amount = _compute_tax(taxable_inc, credits, income_total, n_dependent, has_spouse.astype(int))

    collection = rng.choice([1, 2], size=n, p=[0.80, 0.20])
    base_df = _build_person_df(
        np.arange(1, n + 1), years[0], gender, age_arr, age_group_arr,
        income_salary_gross, income_salary, inc, ded, n_dependent, taxable_inc, credits, tax_amount, collection,
    )
    all_dfs.append(base_df)

    current_df = base_df.copy()

    for yr in years[1:]:
        n_leave   = int(n_per_year * TURNOVER_RATE)
        leave_idx = rng.choice(current_df.index, size=n_leave, replace=False)
        stay_df   = current_df.drop(leave_idx).copy()
        stay_df["年度"]      = yr
        stay_df["年齢"]       = stay_df["年齢"] + 1
        stay_df["年齢区分"] = _age_to_group(stay_df["年齢"].values)

        # 前年比成長率: APPLY_WAGE_GROWTH=True なら年度別、False なら旧挙動（+0.5%固定）
        sal_trend   = SALARY_GROWTH_RATES.get(yr, 1.005) if APPLY_WAGE_GROWTH else 1.005
        pen_trend   = PENSION_GROWTH_RATES.get(yr, 1.005) if APPLY_WAGE_GROWTH else 1.005
        other_trend = 1.005
        noise = rng.normal(1.0, 0.03, size=len(stay_df))

        # 給与収入に年度別賃上げ率を適用し、給与所得を再算出
        stay_df["給与収入"] = (
            stay_df["給与収入"] * sal_trend * noise
        ).clip(0).round(0).astype(int)
        stay_df["給与所得"] = (
            compute_salary_income(stay_df["給与収入"].values, year=yr)
        ).round(0).astype(int)

        # 公的年金収入に年度別改定率を適用（農業・事業・不動産は旧トレンド固定）
        stay_df["雑収入_公的年金等"] = (
            stay_df["雑収入_公的年金等"] * pen_trend * noise
        ).clip(0).round(0).astype(int)
        stay_df["事業所得_農業"] = (stay_df["事業所得_農業"] * other_trend * noise).clip(0).round(0).astype(int)
        for col in ["事業所得_営業等", "不動産所得"]:
            stay_df[col] = (stay_df[col] * other_trend * noise).round(0).astype(int)

        # 年金所得を収入から再計算（年齢に応じた控除を適用）
        stay_df["雑所得_公的年金等"] = compute_pension_income(
            stay_df["雑収入_公的年金等"].values, stay_df["年齢"].values
        ).round(0).astype(int)

        # 扶養変動（8%が毎年変化）
        change_dep = rng.random(len(stay_df)) < 0.08
        stay_df.loc[change_dep, "扶養控除"] = (
            rng.integers(0, 4, size=change_dep.sum()) * 330_000
        )
        stay_df.loc[change_dep, "扶養人数"] = (
            stay_df.loc[change_dep, "扶養控除"] // 330_000
        )

        # 合計所得を全所得列で再計算
        inc_cols = [c for c in ALL_INCOME_COLS if c in stay_df.columns]
        total_inc_s = stay_df[inc_cols].sum(axis=1)

        stay_df["社会保険料控除"] = (
            stay_df["給与収入"] * 0.14
        ).round(0).astype(int)
        stay_df["基礎控除"] = (
            compute_basic_deduction(total_inc_s.values)
        ).round(0).astype(int)

        total_dec_s = _sum_deductions({key: stay_df[col] for key, col in _DEDUCTION_COLS.items()})
        stay_df["課税標準額"] = (total_inc_s - total_dec_s).clip(0).round(0).astype(int)

        # 住宅ローン控除: 年間消滅率で一部が0に
        keep_housing = rng.random(len(stay_df)) >= HOUSING_PARAMS["annual_exit_rate"]
        stay_df["住宅借入金特別控除"] = np.where(
            keep_housing, stay_df["住宅借入金特別控除"].values, 0
        ).astype(int)

        stay_df["寄附金税額控除"] = _furusato_credit(stay_df["課税標準額"].values)

        # 税額控除を更新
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

        # 均等割・所得割を更新（EDA用）
        for col, value in _split_tax(stay_df["年税額"].values).items():
            stay_df[col] = value
        stay_df["控除不足額"]      = 0

        # 人口成長率から目標人数を計算し、流入者数を調整
        target_n  = round(n_per_year * POPULATION_GROWTH_RATES.get(yr, 1.0))
        n_new     = max(0, target_n - len(stay_df))

        # ── 新規流入者（給与は独自水準。給与以外の所得は2026-09-13から初年度と同じ分布で生成）──
        new_ids        = np.arange(current_df["仮ID"].max() + 1,
                                   current_df["仮ID"].max() + n_new + 1)
        new_age_arr    = _generate_ages(rng, n_new)
        new_age_groups = _age_to_group(new_age_arr)
        # 新規流入者の給与は基準年水準に累積成長率を乗じて当該年度の水準に調整
        _sal_base = 3_200_000 * _cumulative_factor(SALARY_GROWTH_RATES, yr)
        _sal_std  = 1_300_000 * _cumulative_factor(SALARY_GROWTH_RATES, yr)
        new_sal_gross  = np.maximum(0, rng.normal(_sal_base, _sal_std, n_new))
        new_sal_net    = compute_salary_income(new_sal_gross, year=yr)
        # 2026-09-13変更: 新規加入者にも給与以外の所得を初年度と同じ確率・分布で持たせる
        # （従来は全て0円固定だったため、年を追うごとに事業所得・不動産所得等の保有者が減っていた）
        new_inc   = _gen_non_salary_incomes(rng, n_new, new_age_arr)
        new_total = _sum_incomes(new_sal_net, new_inc)
        new_dep_n      = rng.integers(0, 3, n_new)
        new_dep        = (new_dep_n * 330_000).astype(int)
        new_spo        = np.where(rng.random(n_new) < 0.20, 330_000, 0).astype(int)
        new_si         = (new_sal_gross * 0.14).round(0).astype(int)
        new_li         = np.where(rng.random(n_new) < 0.79,
                                  rng.integers(10_000, _LIFE_INS_UPPER + 1, size=n_new), 0).astype(int)
        new_eq         = np.where(rng.random(n_new) < 0.38,
                                  rng.integers(5_000, _EARTHQUAKE_INS_UPPER + 1, size=n_new), 0).astype(int)
        new_sbiz       = np.where(rng.random(n_new) < 0.13,
                                  rng.integers(100_000, 840_001, size=n_new), 0).astype(int)
        new_basic      = compute_basic_deduction(new_total).round(0).astype(int)
        new_taxable    = (
            new_total - new_si - new_li - new_eq - new_dep - new_spo - new_basic
        ).clip(0).round(0).astype(int)

        new_donation = np.where(rng.random(n_new) < _DONATION_RATE,
                                rng.integers(10_000, 200_001, size=n_new), 0).astype(int)
        new_zero = np.zeros(n_new, dtype=int)
        new_ded  = {
            "social_ins": new_si, "small_biz": new_sbiz, "life_ins": new_li, "earthquake": new_eq,
            "casualty": new_zero, "medical": new_zero, "disability": new_zero, "widow": new_zero,
            "spouse": new_spo, "spouse_special": new_zero, "dependent": new_dep, "basic": new_basic,
            "working_student": new_zero, "donation": new_donation,
        }
        new_credits = {
            "housing" : _gen_housing_credit(rng, new_age_groups, yr),
            "furusato": _furusato_credit(new_taxable),
            "foreign" : new_zero,
            **_tax_credits(new_taxable, new_inc["income_dividend"],
                           new_inc["sep_stock_listed"], new_inc["sep_dividend_listed"]),
        }
        new_tax = _compute_tax(new_taxable, new_credits, new_total, new_dep_n, (new_spo > 0).astype(int))

        # 性別・徴収区分は、ほかの乱数をすべて引いたあとに、この順番で引く（2026-12-17 の関数化の前と同じ順番）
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
