"""Pipeline reproduzível do BH em Alerta. Nenhuma consulta usa serviços externos."""

import argparse
import calendar
import gzip
import hashlib
import importlib.metadata
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
REGIONS = [
    "Barreiro",
    "Centro-Sul",
    "Leste",
    "Nordeste",
    "Noroeste",
    "Norte",
    "Oeste",
    "Pampulha",
    "Venda Nova",
]
MODEL_CONFIG = json.loads((ROOT / "config/model.json").read_text())
BINS = MODEL_CONFIG["bins"]
SEED = MODEL_CONFIG["seed"]
FEATURES = ["regional", "mes", "dia", "faixa"]
SIZES = [9, 12, 7, 6]
SOURCE = "https://dados.pbh.gov.br/dataset/ocorrencia-sinistro-transito-com-vitima"
RAW_URL = "https://ckan.pbh.gov.br/dataset/2bcb9166-649a-4abe-854d-b4ff87af6fb8/resource/ab0ace16-4f14-4c42-9760-11bc461248c8/download/20261103_sinistro_transito_vitima.csv"


def normalized(value):
    value = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Z0-9]", "", value.upper())


def read_csv(path):
    for encoding in ["utf-8-sig", "latin-1"]:
        try:
            return pd.read_csv(
                path, sep=None, engine="python", encoding=encoding, dtype=str
            )
        except UnicodeDecodeError:
            continue
    raise ValueError("Não foi possível ler a codificação do CSV.")


def clean(frame):
    needed = [
        "ID_SINISTRO_TRANSITO",
        "DATA_HORA_BOLETIM",
        "DESCRICAO_REGIONAL",
        "DESCRICAO_TIPO_ACIDENTE",
    ]
    if any(x not in frame.columns for x in needed):
        raise ValueError("CSV sem as quatro colunas obrigatórias da PBH.")
    d = frame[needed].copy()
    raw_date = d["DATA_HORA_BOLETIM"].fillna("").str.strip()
    # Datas brasileiras e ISO são identificadas por forma, sem inferência ambígua.
    iso = raw_date.str.match(r"^\d{4}-\d{2}-\d{2}")
    dates = pd.Series(pd.NaT, index=d.index, dtype="datetime64[ns]")
    dates.loc[iso] = pd.to_datetime(raw_date[iso], errors="coerce", format="mixed")
    dates.loc[~iso] = pd.to_datetime(
        raw_date[~iso], errors="coerce", dayfirst=True, format="mixed"
    )
    has_time = raw_date.str.contains(r"\d{1,2}:\d{2}", regex=True)
    region_map = {normalized(x): i for i, x in enumerate(REGIONS)}
    region = d["DESCRICAO_REGIONAL"].map(normalized).map(region_map)
    ids = d["ID_SINISTRO_TRANSITO"].fillna("").str.strip()
    reason = np.select(
        [dates.isna(), ~has_time, region.isna(), ids.eq("")],
        ["data_invalida", "hora_ausente", "regional_fora_das_nove", "id_ausente"],
        default="valido",
    )
    log = {str(k): int(v) for k, v in pd.Series(reason).value_counts().items()}
    valid = reason == "valido"
    out = pd.DataFrame(
        {
            "id": ids[valid],
            "date": dates[valid],
            "regional": region[valid].astype(int),
            "tipo": d.loc[valid, "DESCRICAO_TIPO_ACIDENTE"].fillna("Não informado"),
        }
    )
    # Desempate estável torna a deduplicação independente da ordem de arquivos.
    out = (
        out.sort_values(["id", "date", "regional", "tipo"])
        .drop_duplicates("id")
        .reset_index(drop=True)
    )
    log["duplicatas_removidas"] = int(valid.sum() - len(out))
    log["linhas_brutas"] = len(frame)
    log["linhas_validas_unicas"] = len(out)
    if len(out):
        out["period"] = out.date.dt.to_period("M").astype(str)
        out["mes"] = out.date.dt.month - 1
        out["dia"] = out.date.dt.dayofweek
        out["faixa"] = np.searchsorted(
            [end for _, end in BINS[:-1]], out.date.dt.hour, side="right"
        )
    return out, log


def aggregate(d, start, end):
    periods = pd.period_range(start, end, freq="M")
    grid = pd.MultiIndex.from_product(
        [periods.astype(str), range(9), range(7), range(6)],
        names=["period", "regional", "dia", "faixa"],
    )
    counts = (
        d.groupby(["period", "regional", "dia", "faixa"])
        .size()
        .reindex(grid, fill_value=0)
    )
    out = counts.rename("count").reset_index()
    out["mes"] = pd.PeriodIndex(out.period, freq="M").month - 1
    denominators = {}
    for p in periods:
        week = [
            calendar.weekday(p.year, p.month, day)
            for day in range(1, p.days_in_month + 1)
        ]
        for day in range(7):
            denominators[(str(p), day)] = week.count(day)
    out["exposure"] = [denominators[(p, w)] for p, w in zip(out.period, out.dia)]
    out["target"] = out["count"] / out.exposure
    return out.sort_values(["period", "regional", "dia", "faixa"]).reset_index(
        drop=True
    )


def encode(d):
    return np.concatenate(
        [np.eye(size)[d[f].to_numpy(dtype=int)] for f, size in zip(FEATURES, SIZES)],
        axis=1,
    )


def baseline(train, query):
    means = train.groupby(FEATURES).target.mean()
    idx = pd.MultiIndex.from_frame(query[FEATURES])
    return means.reindex(idx).fillna(float(train.target.mean())).to_numpy()


def classify(values, thresholds):
    return np.searchsorted(thresholds, values, side="left")


def metrics(y, prediction, thresholds):
    return {
        "mae": float(mean_absolute_error(y, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(y, prediction))),
        "acerto_faixas": float(
            np.mean(classify(y, thresholds) == classify(prediction, thresholds))
        ),
    }


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
        encoding="utf-8",
    )


def train_pipeline(raw_dir, through="2026-08", version="1.0.0"):
    files = sorted(Path(raw_dir).glob("*.csv"))
    if not files:
        raise ValueError(
            "Nenhum CSV em data/raw/. Baixe a base oficial; fixtures não substituem os dados reais."
        )
    frames, manifest = [], []
    for p in files:
        frame = read_csv(p)
        frames.append(frame)
        manifest.append(
            {
                "arquivo": p.name,
                "linhas": len(frame),
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
        )
    data, quality = clean(pd.concat(frames, ignore_index=True))
    if data.empty:
        raise ValueError("Nenhum registro válido.")
    start = data.date.min().to_period("M")
    end = pd.Period(through, freq="M")
    if end > data.date.max().to_period("M"):
        raise ValueError("O corte não pode ultrapassar o último mês observado.")
    # Não se supõe ausência de sinistros antes/depois da cobertura observada.
    if data.date.min().day > 1:
        start += 1
    inside = (data.period >= str(start)) & (data.period <= str(end))
    quality["fora_do_periodo"] = int((~inside).sum())
    data = data[inside].copy()
    periods = pd.period_range(start, end, freq="M")
    if len(periods) < 36:
        raise ValueError(
            "Exigidos pelo menos 36 meses para validação e teste temporal."
        )
    # Mês totalmente ausente precisa de conferência humana, nunca vira zero silenciosamente.
    absent = sorted(set(periods.astype(str)) - set(data.period))
    if absent:
        raise ValueError(f"Meses inteiramente ausentes: {absent}")
    table = aggregate(data, str(start), str(end))
    assert int(table["count"].sum()) == len(data)
    cut = str(periods[-12])
    train, test = table[table.period < cut].copy(), table[table.period >= cut].copy()
    thresholds = np.quantile(train.target, [1 / 3, 2 / 3]).tolist()
    candidates = MODEL_CONFIG["candidates"]
    train_months = sorted(train.period.unique())
    folds = []
    # Três blocos anuais de validação, sempre com todas as linhas do mês juntas.
    for tail in [36, 24, 12]:
        begin = max(12, len(train_months) - tail)
        stop = min(begin + 12, len(train_months))
        if begin < stop:
            folds.append((train_months[:begin], train_months[begin:stop]))
    cv = []
    for cfg in candidates:
        scores = []
        for fit_months, val_months in folds:
            fit = train[train.period.isin(fit_months)]
            val = train[train.period.isin(val_months)]
            model = RandomForestRegressor(**cfg, random_state=SEED, n_jobs=1)
            model.fit(encode(fit), fit.target)
            scores.append(
                float(mean_absolute_error(val.target, model.predict(encode(val))))
            )
        cv.append(
            {"config": cfg, "mae_folds": scores, "mae_medio": float(np.mean(scores))}
        )
    config = min(cv, key=lambda c: c["mae_medio"])["config"]
    model = RandomForestRegressor(**config, random_state=SEED, n_jobs=1).fit(
        encode(train), train.target
    )
    forest_pred = model.predict(encode(test))
    base_pred = baseline(train, test)
    scores = {
        "random_forest": metrics(test.target, forest_pred, thresholds),
        "baseline": metrics(test.target, base_pred, thresholds),
    }
    selected = min(scores, key=lambda name: scores[name]["mae"])
    selected_pred = forest_pred if selected == "random_forest" else base_pred
    test = test.assign(prediction=selected_pred)
    disparities = []
    grouped_errors = {}
    for feature in ["regional", "faixa"]:
        groups = []
        for value, part in test.groupby(feature):
            error = float(mean_absolute_error(part.target, part.prediction))
            row = {"grupo": int(value), "mae": error, "n": len(part)}
            groups.append(row)
            if error > 1.5 * scores[selected]["mae"]:
                disparities.append({"dimensao": feature, **row})
        grouped_errors[feature] = groups
    query = pd.MultiIndex.from_product(
        [range(n) for n in SIZES], names=FEATURES
    ).to_frame(index=False)
    qpred = (
        model.predict(encode(query))
        if selected == "random_forest"
        else baseline(train, query)
    )
    trees = []
    if selected == "random_forest":
        for est in model.estimators_:
            t = est.tree_
            trees.append(
                {
                    "left": t.children_left.tolist(),
                    "right": t.children_right.tolist(),
                    "feature": t.feature.tolist(),
                    "threshold": t.threshold.tolist(),
                    "value": t.value[:, 0, 0].tolist(),
                }
            )
    reference = [1, 0, 0, 2]
    types = (
        data[data.period < cut]
        .groupby(FEATURES)
        .tipo.agg(lambda x: sorted(x.mode().tolist())[0])
        .to_dict()
    )
    records = []
    for row, value in zip(query[FEATURES].to_numpy(), qpred):
        records.append(
            {"x": row.tolist(), "value": float(value), "tipo": types.get(tuple(row))}
        )
    output = ROOT / "web/assets"
    model_json = {
        "schema_version": 1,
        "version": version,
        "kind": selected,
        "regions": REGIONS,
        "bins": BINS,
        "sizes": SIZES,
        "reference": reference,
        "thresholds": thresholds,
        "trees": trees,
        "records": records,
        "threshold_rule": "baixa <= t1; media <= t2; alta > t2",
    }
    write_json(output / "model.json", model_json)
    packed = len(gzip.compress((output / "model.json").read_bytes()))
    if packed > 5 * 1024 * 1024:
        model_json["trees"] = []
        model_json["kind"] = "lookup_" + selected
        write_json(output / "model.json", model_json)
        packed = len(gzip.compress((output / "model.json").read_bytes()))
    write_json(
        output / "metrics.json",
        {
            "version": version,
            "selected": selected,
            "models": scores,
            "grupos": grouped_errors,
            "avaliado_em": "2026-12-08",
        },
    )
    limitations = [
        "Estimativas agregadas de registros históricos; não representam risco individual ou causalidade.",
        "Sem ajuste por fluxo de veículos, população, extensão viária ou exposição ao trânsito.",
        "Subnotificação, mudanças nos registros e diferenças de completude podem afetar os resultados.",
        "Os recortes usam DATA_HORA_BOLETIM da fonte, que pode diferir do momento do sinistro.",
        "Faixas de horário têm durações diferentes; as estimativas não são taxas por hora.",
        "Categorias Hipercentro e Não informado são excluídas para manter as nove regionais previstas.",
        "Os tercis podem coincidir em distribuições com muitos zeros; as faixas podem ser desbalanceadas.",
        "A escolha entre dois preditores usa o teste final; a métrica do vencedor pode ser otimista. Não houve novo ajuste após o teste.",
        "Revisão por outro integrante, teste com usuários e acompanhamento prospectivo ainda pendentes.",
    ]
    write_json(
        output / "limitacoes.json",
        {"version": version, "avisos": limitations, "disparidades": disparities},
    )
    # Permutação das quatro dimensões originais, sem decompor uma categoria em dummies independentes.
    importance = []
    original = scores["random_forest"]["mae"]
    rng = np.random.RandomState(SEED)
    for feature in FEATURES:
        permuted = test.copy()
        permuted[feature] = rng.permutation(permuted[feature].to_numpy())
        importance.append(
            {
                "variavel": feature,
                "aumento_mae": float(
                    mean_absolute_error(test.target, model.predict(encode(permuted)))
                    - original
                ),
            }
        )
    quality.update(
        {
            "inicio": str(start),
            "fim": str(end),
            "linhas_modelagem": len(table),
            "sinistros_no_periodo": len(data),
            "arquivos": manifest,
            "periodos_completos_declarados": len(periods),
            "corte_justificativa": "Janeiro/2016 a agosto/2026; limites de calendário observados no snapshot. A completude administrativa depende da PBH.",
        }
    )
    card = {
        "schema_version": 1,
        "version": version,
        "trained_at": "2026-12-08",
        "source": SOURCE,
        "raw_url": RAW_URL,
        "license": "Creative Commons Atribuição (CC BY), conforme o catálogo PBH",
        "downloaded_at": "2026-12-08",
        "selected": selected,
        "config": config,
        "seed": SEED,
        "encoding": "one-hot fixa: 9 regionais + 12 meses + 7 dias + 6 faixas = 34 atributos",
        "train_period": [str(train.period.min()), str(train.period.max())],
        "test_period": [str(test.period.min()), str(test.period.max())],
        "n_train": len(train),
        "n_test": len(test),
        "thresholds": thresholds,
        "threshold_rule": model_json["threshold_rule"],
        "model_gzip_bytes": packed,
        "importance_random_forest": importance,
        "cv": cv,
        "validation": "Expanding-window em três blocos de meses, equivalente à validação temporal por grupos; sem divisão de um mês entre treino e validação.",
        "reference": reference,
        "quality": quality,
        "python_version": sys.version.split()[0],
        "versions": {
            p: importlib.metadata.version(p)
            for p in [
                "numpy",
                "pandas",
                "scikit-learn",
                "scipy",
                "joblib",
                "threadpoolctl",
            ]
        },
        "human_review": "pendente por integrante diferente do autor",
        "training_policy": "Modelo avaliado preservado; sem refit com os 12 meses de teste.",
        "model_sha256": hashlib.sha256(
            (output / "model.json").read_bytes()
        ).hexdigest(),
    }
    write_json(output / "model_card.json", card)
    write_json(ROOT / "reports/qualidade_dados.json", quality)
    write_json(
        ROOT / "reports/validacao.json",
        {"cv": cv, "metrics": scores, "selected": selected, "importance": importance},
    )
    train.to_csv(ROOT / "data/processed/train.csv", index=False)
    test.to_csv(ROOT / "data/processed/test.csv", index=False)
    pd.DataFrame(records).assign(x=lambda x: x.x.astype(str)).to_csv(
        ROOT / "reports/previsoes.csv", index=False
    )
    write_json(ROOT / "reports/python_predictions.json", qpred.tolist())
    print(
        json.dumps(
            {
                "quality": quality,
                "metrics": scores,
                "selected": selected,
                "config": config,
                "thresholds": thresholds,
                "gzip_bytes": packed,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default=str(ROOT / "data/raw"))
    parser.add_argument(
        "--through",
        default="2026-08",
        help="Último mês cuja cobertura foi conferida pelo time.",
    )
    parser.add_argument("--version", default="1.0.0")
    args = parser.parse_args()
    train_pipeline(args.raw_dir, args.through, args.version)
