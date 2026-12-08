import json

import numpy as np
import pandas as pd
import pytest

from src.pipeline import (
    FEATURES,
    ROOT,
    aggregate,
    baseline,
    classify,
    clean,
    encode,
    metrics,
    normalized,
    read_csv,
    train_pipeline,
    write_json,
)


def row(id="1", date="2025-11-01 18:00:00", region="CENTRO SUL", tipo="COLISÃO"):
    return dict(
        ID_SINISTRO_TRANSITO=id,
        DATA_HORA_BOLETIM=date,
        DESCRICAO_REGIONAL=region,
        DESCRICAO_TIPO_ACIDENTE=tipo,
        NUMERO_BOLETIM="não publicar",
        GEOMETRIA="não publicar",
    )


@pytest.mark.parametrize(
    "name", ["Centro Sul", "CENTRO-SUL", "centro sul", "Céntro-Sul"]
)
def test_normalize_region(name):
    assert normalized(name) == normalized("Centro-Sul")
    d, _ = clean(pd.DataFrame([row(region=name)]))
    assert d.regional.tolist() == [1]


@pytest.mark.parametrize(
    "encoding,sep", [("utf-8", ","), ("latin-1", ";"), ("utf-8-sig", ";")]
)
def test_csv_encodings(tmp_path, encoding, sep):
    path = tmp_path / "fixture.csv"
    pd.DataFrame([row()]).to_csv(path, sep=sep, index=False, encoding=encoding)
    assert read_csv(path).DESCRICAO_TIPO_ACIDENTE.iloc[0] == "COLISÃO"


def test_missing_schema():
    with pytest.raises(ValueError, match="colunas"):
        clean(pd.DataFrame({"erro": [1]}))


def test_invalid_count_and_minimization():
    d, log = clean(
        pd.DataFrame(
            [
                row(),
                row("2", "inválida"),
                row("3", "2025-11-01"),
                row("4", region="Hipercentro"),
                row(""),
            ]
        )
    )
    assert len(d) == 1
    assert all(
        log[k] == 1
        for k in [
            "data_invalida",
            "hora_ausente",
            "regional_fora_das_nove",
            "id_ausente",
        ]
    )
    assert not {"GEOMETRIA", "NUMERO_BOLETIM"}.intersection(d.columns)


@pytest.mark.parametrize(
    "hour,expected",
    [
        (0, 0),
        (5, 0),
        (6, 1),
        (9, 1),
        (10, 2),
        (13, 2),
        (14, 3),
        (17, 3),
        (18, 4),
        (21, 4),
        (22, 5),
        (23, 5),
    ],
)
def test_hour_boundaries(hour, expected):
    d, _ = clean(pd.DataFrame([row(date=f"2025-11-01 {hour:02}:59:00")]))
    assert d.faixa.iloc[0] == expected


def test_brazilian_date():
    d, _ = clean(pd.DataFrame([row(date="01/11/2025 18:00:00")]))
    assert d.date.iloc[0] == pd.Timestamp("2025-11-01 18:00:00")


def test_hour_configuration_is_applied(monkeypatch):
    import src.pipeline as pipeline

    monkeypatch.setattr(
        pipeline, "BINS", [[0, 4], [4, 8], [8, 12], [12, 16], [16, 20], [20, 24]]
    )
    d, _ = clean(pd.DataFrame([row(date="2025-11-01 05:59:00")]))
    assert d.faixa.iloc[0] == 1


def test_deduplicate_order_independent():
    source = pd.DataFrame([row(), row(), row("2"), row("2", region="OESTE")])
    first, log = clean(source)
    second, _ = clean(source.sample(frac=1, random_state=7))
    pd.testing.assert_frame_equal(first, second)
    assert log["duplicatas_removidas"] == 2


def test_zero_grid_and_calendar_denominator():
    # Outubro/2025: 4 sábados. Novembro/2025: 5 sábados.
    d, _ = clean(
        pd.DataFrame(
            [row(str(i), date="2025-11-01 18:00:00") for i in range(10)]
            + [row("out", date="2025-10-04 18:00:00")]
        )
    )
    t = aggregate(d, "2025-10", "2025-11")
    assert len(t) == 2 * 9 * 7 * 6
    assert t["count"].sum() == 11
    nov = t.query(
        "period == '2025-11' and regional == 1 and dia == 5 and faixa == 4"
    ).iloc[0]
    octo = t.query(
        "period == '2025-10' and regional == 1 and dia == 5 and faixa == 4"
    ).iloc[0]
    assert nov.target == 2 and nov.exposure == 5
    assert octo.target == 0.25 and octo.exposure == 4
    assert (t.target == 0).sum() == len(t) - 2


def test_baseline_uses_training_and_fallback():
    train = pd.DataFrame(
        [[0, 0, 0, 0, 1.0], [0, 0, 0, 0, 3.0]], columns=FEATURES + ["target"]
    )
    query = pd.DataFrame([[0, 0, 0, 0], [8, 11, 6, 5]], columns=FEATURES)
    assert baseline(train, query).tolist() == [2.0, 2.0]


def test_onehot_contract():
    d = pd.DataFrame([[0, 0, 0, 0], [8, 11, 6, 5]], columns=FEATURES)
    values = encode(d)
    assert values.shape == (2, 34)
    assert values.sum(axis=1).tolist() == [4, 4]
    assert np.flatnonzero(values[1]).tolist() == [8, 20, 27, 33]


def test_metrics_manual_and_threshold_ties():
    assert classify([0, 0.25, 0.25001, 0.75, 0.75001], [0.25, 0.75]).tolist() == [
        0,
        0,
        1,
        1,
        2,
    ]
    assert classify([0, 0.1], [0, 0]).tolist() == [0, 2]
    m = metrics([0, 1, 2], [0, 0, 2], [0.5, 1.5])
    assert m["mae"] == pytest.approx(1 / 3)
    assert m["rmse"] == pytest.approx(np.sqrt(1 / 3))
    assert m["acerto_faixas"] == pytest.approx(2 / 3)


def test_json_rejects_nonfinite(tmp_path):
    with pytest.raises(ValueError):
        write_json(tmp_path / "bad.json", {"value": float("nan")})


def test_missing_real_data_stops(tmp_path):
    with pytest.raises(ValueError, match="Nenhum CSV"):
        train_pipeline(tmp_path)


def test_executed_temporal_evaluation():
    train = pd.read_csv(ROOT / "data/processed/train.csv")
    test = pd.read_csv(ROOT / "data/processed/test.csv")
    card = json.loads((ROOT / "web/assets/model_card.json").read_text())
    saved = json.loads((ROOT / "web/assets/metrics.json").read_text())
    assert train.period.max() < test.period.min()
    assert test.period.nunique() == 12
    assert len(train) == 43848 and len(test) == 4536
    assert train["count"].sum() + test["count"].sum() == 127283
    actual = metrics(test.target, test.prediction, card["thresholds"])
    for key in actual:
        assert actual[key] == pytest.approx(saved["models"][saved["selected"]][key])
    assert card["thresholds"] == pytest.approx(
        np.quantile(train.target, [1 / 3, 2 / 3])
    )
    assert test.prediction.min() >= 0


def test_real_data_metamorphic():
    path = ROOT / "data/raw/20261103_sinistro_transito_vitima.csv"
    if not path.exists():
        pytest.skip("CSV bruto fica fora do repositório público; teste local.")
    raw = read_csv(path)
    first, _ = clean(raw)
    second, log = clean(
        pd.concat([raw.sample(frac=1, random_state=42), raw], ignore_index=True)
    )
    pd.testing.assert_frame_equal(first, second)
    assert log["duplicatas_removidas"] == len(first)
