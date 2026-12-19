"""
tax_reform.py
=============
法律・条例で決まる税額の計算と、税制改正の補正ルール（01〜06 が使う共通モジュール）

【構成】
  年度別の表      : 給与所得控除の最低額・均等割・非課税基準など。改正されたら施行年度の行を足す
  compute_* 関数  : 給与所得・公的年金等の所得・基礎控除・非課税の判定など
  REFORMS（末尾） : 期間限定の補正と、個人データでは表せない改正の補正

改正の種類ごとの書き方は、README の「税制改正に対応したいとき」を参照。

【実行例】REFORMS を変えたら、記録（models/tax_reform_snapshot.json）を更新する
  uv run python 02_src_py/tax_reform.py
"""

import json
import os
import numpy as np
import pandas as pd
from config import (
    TARGET_COL,
    TAX_REFORM_SNAPSHOT_PATH,
)


# ─── 法律・条例で決まる値（年度別の表） ────────────────────────────────────────
# キーは住民税の年度。改正されたら施行年度の行を足す（古い行は過去の年度の計算に使うので消さない）。
# 「自治体固有」の値は、実データの自治体に合わせて直す

# 給与所得控除の最低額（令和7年度税制改正で、2026年度から65万円）
SALARY_DEDUCTION_FLOOR = {2020: 550_000, 2026: 650_000}

# 均等割（道府県1,800円＋市町村3,500円）。自治体固有（標準の5,000円に超過課税を足した額）。
# 2024年度からは森林環境税1,000円を含む（住民税が1,000円減ったため、合計は同じ）
MIN_TAX_BY_YEAR = {2020: 5_300}

# 非課税基準（地方税法第295条）。自治体固有（1級地の額）
NON_TAXABLE_BY_YEAR = {
    2020: {
        "per_person": 350_000,   # 本人と扶養親族等の1人あたり
        "flat"      : 100_000,   # 全員に足す額
        "family_add": 210_000,   # 配偶者・扶養親族がいる人に足す額
    },
}

# 住宅ローン控除の住民税の上限。入居した年で違うため、高い方を使う
# （令和3年までの入居などは136,500円、令和4年以降の入居は原則97,500円）
HOUSING_CREDIT_UPPER = {2020: 136_500}

# 扶養控除（一般）の1人あたりの額
DEPENDENT_DEDUCTION = 330_000

# 特定親族特別控除（19〜22歳の親族。令和7年度税制改正）の上限。親族の所得が増えると減る
SPECIAL_RELATIVE_DEDUCTION_MAX = {2026: 450_000}

# 所得割の税率（道府県4%＋市町村6%）
INCOME_LEVY_RATE = 0.10


def _by_year(table: dict, year: int):
    """year 以前で最も新しい年度の値を返す（表の最初の年度より前なら、エラーで止める）"""
    keys = [k for k in table if k <= int(year)]
    if not keys:
        raise ValueError(f"{year}年度の値が表にありません（表の最初は {min(table)} 年度）")
    return table[max(keys)]


def get_min_tax(year: int) -> int:
    """均等割（課税者の税額の下限）"""
    return _by_year(MIN_TAX_BY_YEAR, year)


def get_housing_credit_upper(year: int) -> int:
    """住宅ローン控除の住民税の上限"""
    return _by_year(HOUSING_CREDIT_UPPER, year)


def get_special_relative_deduction_max(year: int) -> int:
    """特定親族特別控除の住民税の上限（2026年度から）"""
    return _by_year(SPECIAL_RELATIVE_DEDUCTION_MAX, year)


# ─── 所得・控除・非課税の計算 ──────────────────────────────────────────────────
def _calc_salary_deduction(income: np.ndarray, floor: float) -> np.ndarray:
    """給与所得控除額（令和2年分以降の速算式。最低額は floor）

    国税庁の表の「162.5万円まで55万円」は、収入×40%−10万円 と floor の大きい方を取るのと同じ
    """
    d = np.where(
        income <= 1_800_000,
        np.maximum(income * 0.40 - 100_000, floor),
        np.where(
            income <= 3_600_000,
            np.maximum(income * 0.30 + 80_000,  floor),
            np.where(
                income <= 6_600_000,
                np.maximum(income * 0.20 + 440_000, floor),
                np.where(
                    income <= 8_500_000,
                    np.maximum(income * 0.10 + 1_100_000, floor),
                    np.maximum(1_950_000.0, floor),
                ),
            ),
        ),
    )
    return d


def compute_salary_deduction(income_gross: np.ndarray, year: int) -> np.ndarray:
    """給与収入から、その年度の給与所得控除額を計算する"""
    floor = _by_year(SALARY_DEDUCTION_FLOOR, year)
    return _calc_salary_deduction(np.asarray(income_gross, dtype=float), float(floor))


def compute_salary_income(income_gross: np.ndarray, year: int) -> np.ndarray:
    """給与収入 − 給与所得控除

    例: 給与収入120万円の給与所得は、2025年度が65万円、2026年度が55万円（最低額の引き上げ）。
        350万円なら、控除が最低額を超えているため、どちらも237万円
    """
    gross     = np.asarray(income_gross, dtype=float)
    deduction = compute_salary_deduction(gross, year)
    return np.maximum(gross - deduction, 0.0)


def compute_pension_income(gross: np.ndarray, age: np.ndarray) -> np.ndarray:
    """公的年金等の収入から雑所得を計算する（令和2年分以降の速算式。65歳で控除額が変わる）"""
    gross  = np.asarray(gross, dtype=float)
    age    = np.asarray(age,   dtype=float)
    income = np.zeros_like(gross)

    # 65歳未満
    m = age < 65
    g = gross[m]
    income[m] = np.maximum(np.where(
        g <= 600_000, 0,
        np.where(g <= 1_300_000, g - 600_000,
        np.where(g <= 4_100_000, g * 0.75 - 275_000,
        np.where(g <= 7_700_000, g * 0.85 - 685_000,
        np.where(g <= 10_000_000, g * 0.95 - 1_455_000, g - 1_955_000))))), 0)

    # 65歳以上
    m = ~m
    g = gross[m]
    income[m] = np.maximum(np.where(
        g <= 1_100_000, 0,
        np.where(g <= 3_300_000, g - 1_100_000,
        np.where(g <= 4_100_000, g * 0.75 - 275_000,
        np.where(g <= 7_700_000, g * 0.85 - 685_000,
        np.where(g <= 10_000_000, g * 0.95 - 1_455_000, g - 1_955_000))))), 0)

    return income


def compute_income_tax_rate(taxable_income_resident: np.ndarray) -> np.ndarray:
    """所得税の限界税率（復興特別所得税2.1%を含む）。ふるさと納税の控除の推計に使う

    課税所得は、住民税の値で代用する（所得税の方が控除が大きいため、税率は高めに出ることがある）
    """
    income = np.asarray(taxable_income_resident, dtype=float)
    rate = np.where(
        income <= 1_950_000, 0.05,
        np.where(income <= 3_300_000, 0.10,
        np.where(income <= 6_950_000, 0.20,
        np.where(income <= 9_000_000, 0.23,
        np.where(income <= 18_000_000, 0.33,
        np.where(income <= 40_000_000, 0.40,
                 0.45))))))
    return rate * 1.021


def estimate_furusato_resident_deduction(
    taxable_income: np.ndarray,
    donation_rate: float,
    one_stop_ratio: float,
) -> np.ndarray:
    """ふるさと納税の住民税からの控除額を、課税所得から推計する（寄附額 = 課税所得 × donation_rate）

    ワンストップ特例 : 寄附額 − 2,000円（全額を住民税から控除）
    確定申告         : (寄附額 − 2,000円) × (1 − 所得税率)（残りは所得税から控除）
    どちらも所得割の20%を上限とし、one_stop_ratio の割合で平均する
    """
    income    = np.asarray(taxable_income, dtype=float)
    tax_rate  = compute_income_tax_rate(income)

    donation  = income * donation_rate
    net       = np.maximum(donation - 2_000, 0.0)
    upper     = income * INCOME_LEVY_RATE * 0.20   # 所得割の20%

    deduct_one_stop = np.minimum(net, upper)
    deduct_final    = np.minimum(net * (1.0 - tax_rate), upper)

    deduct = one_stop_ratio * deduct_one_stop + (1.0 - one_stop_ratio) * deduct_final
    return deduct.round(0)


def compute_non_taxable_flag(
    income_total: np.ndarray,
    n_dependents: np.ndarray,
    has_spouse:   np.ndarray,
    year: int | None = None,
) -> np.ndarray:
    """均等割・所得割とも非課税の人を True で返す（地方税法第295条）

    1級地の場合: 扶養なしは合計所得45万円以下、扶養ありは 35万円 × (1 + 人数) + 31万円 以下。
    人数は控除対象配偶者と扶養親族。配偶者特別控除だけの配偶者は含まない。
    year を省略すると、表の最新の基準を使う
    """
    nt = NON_TAXABLE_BY_YEAR[max(NON_TAXABLE_BY_YEAR)] if year is None else _by_year(NON_TAXABLE_BY_YEAR, year)
    n_family  = np.asarray(has_spouse, dtype=int) + np.asarray(n_dependents, dtype=int)
    threshold = nt["per_person"] * (1 + n_family) + nt["flat"]
    threshold = np.where(n_family > 0, threshold + nt["family_add"], threshold)
    return np.asarray(income_total, dtype=float) <= threshold


def non_taxable_flag_from_df(df: pd.DataFrame) -> np.ndarray:
    """データの各行を、その年度の基準で非課税か判定する

    扶養人数の列がなければ扶養控除の額から計算し、年度の列がなければ最新の基準を使う
    """
    n_dep = df["扶養人数"].values if "扶養人数" in df.columns \
        else (df["扶養控除"].values / DEPENDENT_DEDUCTION).round().astype(int)
    income     = df["総所得金額等"].values
    has_spouse = (df["配偶者控除"].values > 0).astype(int)
    if "年度" not in df.columns:
        return compute_non_taxable_flag(income, n_dep, has_spouse)
    years      = df["年度"].values
    flag       = np.zeros(len(df), dtype=bool)
    for y in np.unique(years):
        m = years == y
        flag[m] = compute_non_taxable_flag(income[m], n_dep[m], has_spouse[m], year=int(y))
    return flag


def min_tax_for_rows(df: pd.DataFrame) -> np.ndarray:
    """各行の年度の均等割を返す（予測値の下限に使う）"""
    return df["年度"].map({y: get_min_tax(y) for y in df["年度"].unique()}).values


def compute_basic_deduction(income_total: np.ndarray) -> np.ndarray:
    """住民税の基礎控除（令和2年分以降）。合計所得2,400万円を超えると段階的に減る"""
    income = np.asarray(income_total, dtype=float)
    return np.where(
        income <= 24_000_000, 430_000,
        np.where(
            income <= 24_500_000, 290_000,
            np.where(
                income <= 25_000_000, 150_000,
                0.0,
            ),
        ),
    )


# ─── 補正ルールの読み込みと適用 ────────────────────────────────────────────────
def load_reforms(target_year: int, reform_type: str = None) -> list:
    """REFORMS から、有効で、target_year までに施行された補正を取り出す

    どの年度の行に掛けるかは、補正関数の中で決める
    """
    reforms = []
    for r in sorted(REFORMS, key=lambda r: (r["name"], r["effective_year"])):
        if not r["active"] or r["effective_year"] > target_year:
            continue
        if reform_type and r["reform_type"] != reform_type:
            continue
        params = dict(r["params"])
        params["_effective_year"] = int(r["effective_year"])
        params["_one_time"]       = bool(r["one_time"])
        reforms.append({"name": r["name"], "func": r["func"], "params": params})
    return reforms


def apply_reforms(df: pd.DataFrame, reforms: list) -> pd.DataFrame:
    """load_reforms で取り出した補正を順番に掛ける"""
    for r in reforms:
        if r["func"] is None:
            print(f"  ⚠ 補正関数が未設定: {r['name']}（集計で扱う補正は 06 が処理する。REFORMS の func を確認）")
            continue
        df = r["func"](df, r["params"])
    return df


def print_reform_summary(reforms: list, label: str = ""):
    """掛ける補正の一覧を表示する"""
    tag = f"[{label}] " if label else ""
    if not reforms:
        print(f"  {tag}適用する補正なし")
        return
    print(f"  {tag}適用補正: {len(reforms)}件")
    for r in reforms:
        eff  = r["params"]["_effective_year"]
        once = "単年" if r["params"]["_one_time"] else "継続"
        print(f"    - {r['name']} (施行{eff}年・{once})")


# ─── 補正ルールの記録（閲覧専用。計算には使わない） ────────────────────────────
def reforms_snapshot() -> dict:
    """REFORMS を JSON に書ける形にする（関数は名前にする）"""
    return {
        "_注意": [
            "自動生成ファイル。編集しても計算には反映されない（パイプラインはこのファイルを読まない）。",
            "設定の変更は 02_src_py/tax_reform.py の REFORMS で行い、uv run python 02_src_py/tax_reform.py を実行して上書きする。",
        ],
        "generated_by": "02_src_py/tax_reform.py",
        "reforms": [
            {k: (v.__name__ if callable(v) else v) for k, v in r.items()}
            for r in REFORMS
        ],
    }


def write_reform_snapshot(path: str = TAX_REFORM_SNAPSHOT_PATH) -> None:
    """REFORMS を JSON に書き出す（設定が変わったときだけ差分が出るように、日時は入れない）"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(reforms_snapshot(), f, ensure_ascii=False, indent=2)
        f.write("\n")


def check_reform_snapshot(path: str = TAX_REFORM_SNAPSHOT_PATH) -> bool:
    """記録が REFORMS と違えば警告する（自動では更新しない）"""
    if not os.path.exists(path):
        print(f"  ⚠ 補正ルールの記録がありません（{path}）。uv run python 02_src_py/tax_reform.py を実行してください")
        return False
    with open(path, encoding="utf-8") as f:
        saved = json.load(f)
    if saved != json.loads(json.dumps(reforms_snapshot(), ensure_ascii=False)):
        print(f"  ⚠ 補正ルールの記録（{path}）が tax_reform.py の REFORMS と一致しません。"
              "uv run python 02_src_py/tax_reform.py を実行して更新してください（計算は REFORMS を使うため結果には影響しない）")
        return False
    return True


# ─── 補正関数 ──────────────────────────────────────────────────────────────────
def _apply_teigaku_reduction(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """定額減税: 施行年の課税者の税額に本人分の1万円を足し、一時的な減税を除いて学習させる

    非課税（0円）の人は減税を受けていないので足さない。扶養親族の分も足さない。今は無効。実データは減税前の税額に直してから使い、ダミーデータには減税が
    ないため（ダミーデータで有効にすると、予測が過大になる）
    """
    amount   = int(params["amount_per_person"])
    eff_year = int(params["_effective_year"])

    if "年度" not in df.columns:
        return df

    mask = (df["年度"] == eff_year) & (df[TARGET_COL] > 0)
    n    = int(mask.sum())
    if n == 0:
        return df

    df = df.copy()
    df.loc[mask, TARGET_COL] = df.loc[mask, TARGET_COL] + amount
    print(f"    定額減税補正 ({eff_year}年): {n:,}人 × +{amount/1e4:.0f}万円 = +{amount*n/1e8:.2f}億円")
    return df


# ─── 税制改正の補正ルール ──────────────────────────────────────────────────────
# 1つの改正を1つの辞書で書く。年度別の表や compute_* で計算している改正は、二重に掛かるので書かない
#   func           : 補正関数。06 で合計に掛けるものは None
#   reform_type    : label_correction（04 の学習ラベル）/ feature_correction（05 の特徴量）/ macro_correction（06 の合計）
#   effective_year : 施行年度
#   one_time       : 単年の改正か（一覧の表示用。どの年度の行に掛けるかは補正関数で決める）
#   active         : False なら掛けない
#   params         : 補正に渡す値。old_limit・new_limit・age_from・age_to は改正内容の記録で、計算には使わない
REFORMS: list = [
    {
        "name": "teigaku_reduction",
        "func": _apply_teigaku_reduction,
        "reform_type": "label_correction",
        "effective_year": 2024,
        "one_time": True,
        "active": False,
        "params": {"amount_per_person": 10_000},
        "memo": "実データ投入時に定額減税前税額へ加工済みとするため active=False（モデル内補正は不要）",
    },
    {
        "name": "dependent_income_limit",
        "func": None,
        "reform_type": "macro_correction",
        "effective_year": 2026,
        "one_time": False,
        "active": False,
        "params": {"old_limit": 480_000, "new_limit": 580_000},
        "memo": "扶養要件引き上げ（扶養可能所得 48万→58万）。家族関係データが不足するため無効。有効にすると06で集計補正する",
    },
    {
        "name": "special_dependent_allowance",
        "func": None,
        "reform_type": "macro_correction",
        "effective_year": 2026,
        "one_time": False,
        "active": False,
        "params": {"age_from": 19, "age_to": 22},
        "memo": "特定親族特別控除（19〜22歳の扶養親族）。扶養親族の年齢データが不足するため無効。有効にすると06で集計補正する",
    },
]


if __name__ == "__main__":
    if os.path.basename(os.getcwd()) == "02_src_py":
        os.chdir("..")
    write_reform_snapshot()
    print(f"→ {TAX_REFORM_SNAPSHOT_PATH} を更新しました\n")
    print(f"{'name':30s} {'reform_type':18s} {'施行':>5s} {'単年':>4s} {'有効':>4s}  params")
    for r in REFORMS:
        print(f"{r['name']:30s} {r['reform_type']:18s} {r['effective_year']:>5d} "
              f"{'○' if r['one_time'] else '':>4s} {'○' if r['active'] else '×':>4s}  {r['params']}")
