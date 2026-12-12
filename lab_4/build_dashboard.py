"""
Сравнительный дашборд методов кластеризации (лабораторные 1-3, датасет lollypops).
  python3 build_dashboard.py         -> dist/index.html (самодостаточный файл)
  python3 build_dashboard.py --bi    -> + bi/*.csv и bi/clustering.db (Grafana / Superset / Power BI)
"""
from __future__ import annotations
import argparse, json, sqlite3, urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.interpolate import UnivariateSpline
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, HDBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score)

SEED = 0
URL = "https://drive.google.com/uc?export=download&id=1QRqfKa4DSz3PTk0fhpB854Rcl3wyRs1c"
FEATURES = [f"V{i}" for i in range(1, 12)]
BLOCKS = {"Качество жизни": [0, 1, 2, 3], "Заменитель сладкого": [4, 5],
          "Концентрация внимания": [6, 7], "Лечебные цели": [8, 9, 10]}


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        print("Скачиваю датасет...")
        urllib.request.urlretrieve(URL, path)
    df = pd.read_csv(path, sep=";")
    assert list(df.columns) == FEATURES and not df.isna().any().any()
    return df


def ward_threshold(Z, trsh=.01, limits=(3, 25)):
    w = max(limits[0], min(limits[1], int(trsh * Z.shape[0])))
    d = np.sort(Z[:, 2])
    deriv = np.diff(np.convolve(d, np.ones(w) / w, mode="valid"), n=2)
    t = d[np.argmax(deriv) + w // 3 + 1]
    return float(t), int(len(np.unique(fcluster(Z, t=t, criterion="distance"))))


def kmeans_elbow(inertias, trsh=.325, min_inertia_trsh=.05):
    y = np.asarray(inertias, float)
    yn = (y - y.min()) / (y.max() - y.min()) * len(y)
    x = np.arange(1, len(y) + 1)
    spline = UnivariateSpline(x, yn, k=4, w=np.linspace(0, len(y), len(y))[::-1])
    xs = np.linspace(x.min(), x.max(), 1000)
    ys = spline(xs)
    diff = np.abs(np.diff(ys)) / np.abs(np.diff(xs))
    cond = (diff[1:] < trsh) & (diff[:-1] > trsh) & (ys[1:-1] / len(y) >= min_inertia_trsh)
    return int(xs[np.where(cond)[0] + 1][-1]), yn, xs, ys


def inertia_of(X, labels, keep):
    return float(sum(((X[keep & (labels == c)] - X[keep & (labels == c)].mean(0)) ** 2).sum()
                     for c in np.unique(labels[keep])))


def score(X, labels):
    labels = np.asarray(labels)
    keep = labels != -1
    uniq = [len(np.unique(X[labels == c], axis=0)) for c in np.unique(labels[keep])]
    out = {"k": int(len(uniq)), "noise": int((~keep).sum()), "coverage": round(float(keep.mean()), 4),
           "inertia": round(inertia_of(X, labels, keep), 2),
           "degenerate": bool(uniq) and max(uniq) == 1}
    for tag, XX, ll in (("subset", X[keep], labels[keep]),
                        ("all", X, np.where(keep, labels, labels.max() + 1))):
        out[tag] = ({"sil": round(float(silhouette_score(XX, ll)), 4),
                     "db": round(float(davies_bouldin_score(XX, ll)), 4),
                     "ch": round(float(calinski_harabasz_score(XX, ll)), 1)}
                    if 2 <= len(np.unique(ll)) < len(ll) else None)
    return out


def semantic(profile):
    gains = {name: float(np.mean([profile[i] for i in idx]) -
                         np.mean([profile[j] for j in range(11) if j not in idx]))
             for name, idx in BLOCKS.items()}
    best = max(gains, key=gains.get)
    return best if gains[best] > .5 else "Смешанный профиль"


def make_config(cid, method, params, X, labels, combo_strings):
    labels = np.asarray(labels)
    clusters = []
    for c in sorted(np.unique(labels)):
        sel = labels == c
        prof = X[sel].mean(0)
        vals, cnts = np.unique(combo_strings[sel], return_counts=True)
        clusters.append({"id": int(c), "size": int(sel.sum()), "share": round(float(sel.mean()), 4),
                         "profile": [round(float(v), 3) for v in prof], "unique": int(len(vals)),
                         "top_combo": str(vals[np.argmax(cnts)]), "top_share": int(cnts.max()),
                         "semantic": "Шум / редкие паттерны" if c == -1 else semantic(prof)})
    return {"id": cid, "method": method, "params": params, "labels": labels.tolist(),
            "metrics": score(X, labels), "clusters": clusters}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_lollypops.dat")
    ap.add_argument("--template", default="template.html")
    ap.add_argument("--out", default="dist/index.html")
    ap.add_argument("--bi", action="store_true")
    args = ap.parse_args()

    df = load_data(Path(args.data))
    X = df.to_numpy(float)
    n, p = X.shape
    combs, counts = np.unique(X, axis=0, return_counts=True)
    order = np.argsort(-counts)
    combo_strings = np.array([", ".join(str(int(v)) for v in row) for row in X])
    dup_of = {", ".join(str(int(v)) for v in c): int(k) for c, k in zip(combs, counts)}

    Z = linkage(X, method="ward")
    ward_t, ward_k = ward_threshold(Z)
    inertias = [KMeans(k, init="k-means++", n_init=15, random_state=SEED).fit(X).inertia_ for k in range(1, 16)]
    elbow, inorm, sx, sy = kmeans_elbow(inertias)
    pca = PCA(n_components=2, random_state=SEED)
    P = pca.fit_transform(X)

    configs = []
    for k in range(2, 11):
        configs.append(make_config(f"ward-{k}", "ward", {"k": k}, X,
                       AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X), combo_strings))
        configs.append(make_config(f"kmeans-{k}", "kmeans", {"k": k}, X,
                       KMeans(k, n_init=15, random_state=SEED).fit_predict(X), combo_strings))
    for eps in (0.5, 0.7, 1.0, 1.2, 1.5, 1.8, 2.0, 2.5):
        for ms in (5, 10, 15, 25, 40):
            configs.append(make_config(f"dbscan-{eps}-{ms}", "dbscan", {"eps": eps, "min_samples": ms}, X,
                           DBSCAN(eps=eps, min_samples=ms).fit_predict(X), combo_strings))
    for mcs in (5, 10, 15, 20, 25, 30, 40, 50):
        configs.append(make_config(f"hdbscan-{mcs}", "hdbscan", {"min_cluster_size": mcs}, X,
                       HDBSCAN(min_cluster_size=mcs).fit_predict(X), combo_strings))
    by_id = {c["id"]: c for c in configs}

    defaults = list(dict.fromkeys([f"ward-{ward_k}", "ward-4", f"kmeans-{elbow}", "kmeans-5",
                                   "dbscan-0.7-25", "hdbscan-25"]))
    ari = [[round(float(adjusted_rand_score(by_id[a]["labels"], by_id[b]["labels"])), 3)
            for b in defaults] for a in defaults]
    curves = {m: [{"k": c["params"]["k"], **c["metrics"]["subset"], "inertia": c["metrics"]["inertia"]}
                  for c in configs if c["method"] == m] for m in ("ward", "kmeans")}

    full = dendrogram(Z, no_plot=True)
    trunc = dendrogram(Z, no_plot=True, truncate_mode="lastp", p=20)
    groups = []
    for name, idx in BLOCKS.items():
        sub = df[(df[[FEATURES[i] for i in idx]] == 5).any(axis=1)]
        groups.append({"group": name, "n": int(len(sub)), "means": [round(float(v), 3) for v in sub.mean(0)]})

    payload = {
        "meta": {"n": n, "p": p, "scale": [int(X.min()), int(X.max())], "unique_combos": int(len(combs)),
                 "duplicates": int(n - len(combs)), "dup_share": round(1 - len(combs) / n, 4),
                 "threes_share": round(float((X == 3).mean()), 4),
                 "ward_threshold": round(ward_t, 4), "ward_k": ward_k, "elbow_k": elbow,
                 "evr": [round(float(v), 4) for v in pca.explained_variance_ratio_],
                 "sklearn": sklearn.__version__},
        "features": {"names": FEATURES, "blocks": BLOCKS,
                     "stats": [{"name": f, "mean": round(float(df[f].mean()), 3), "std": round(float(df[f].std()), 3),
                                "counts": [int((df[f] == v).sum()) for v in (2, 3, 4, 5)]} for f in FEATURES],
                     "corr": [[round(float(v), 3) for v in row] for row in df.corr().to_numpy()]},
        "combos": [{"label": ", ".join(str(int(v)) for v in combs[i]), "count": int(counts[i])} for i in order],
        "groups": groups,
        "pca": {"coords": [[round(float(a), 4), round(float(b), 4)] for a, b in P],
                "dup": [dup_of[s] for s in combo_strings], "combo": combo_strings.tolist()},
        "dendro": {"icoord": full["icoord"], "dcoord": full["dcoord"], "leaves": full["leaves"],
                   "linkage": [[int(a), int(b), round(float(d), 4), int(s)] for a, b, d, s in Z],
                   "trunc": {"icoord": trunc["icoord"], "dcoord": trunc["dcoord"], "ivl": trunc["ivl"]}},
        "elbow": {"k": list(range(1, 16)), "inertia": [round(float(v), 2) for v in inertias],
                  "norm": [round(float(v), 4) for v in inorm],
                  "spline_x": [round(float(v), 4) for v in sx], "spline_y": [round(float(v), 4) for v in sy]},
        "curves": curves, "configs": configs, "defaults": defaults,
        "ari": {"ids": defaults, "matrix": ari},
    }

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    html = Path(args.template).read_text(encoding="utf-8")
    out.write_text(html.replace("/*__PAYLOAD__*/null",
                   json.dumps(payload, ensure_ascii=False, separators=(",", ":"))), encoding="utf-8")
    print(f"Готово: {out} ({out.stat().st_size/1024:.0f} КБ), конфигураций: {len(configs)}")

    if args.bi:
        bi = Path("bi"); bi.mkdir(exist_ok=True)
        t_obj = df.copy(); t_obj.insert(0, "object_id", range(n))
        t_obj["pc1"], t_obj["pc2"] = P[:, 0], P[:, 1]
        t_obj["combo"] = combo_strings
        t_obj["dup_count"] = t_obj["combo"].map(dup_of)
        t_assign = pd.DataFrame([{"config_id": c["id"], "object_id": i, "cluster": int(l)}
                                 for c in configs for i, l in enumerate(c["labels"])])
        t_clust = pd.DataFrame([{"config_id": c["id"], "cluster": cl["id"], "size": cl["size"], "share": cl["share"],
                                 "semantic": cl["semantic"], "unique_combos": cl["unique"],
                                 **{f: cl["profile"][j] for j, f in enumerate(FEATURES)}}
                                for c in configs for cl in c["clusters"]])
        t_met = pd.DataFrame([{"config_id": c["id"], "method": c["method"],
                               "params": json.dumps(c["params"], ensure_ascii=False),
                               "k": c["metrics"]["k"], "noise": c["metrics"]["noise"],
                               "coverage": c["metrics"]["coverage"], "inertia": c["metrics"]["inertia"],
                               "degenerate": int(c["metrics"]["degenerate"]),
                               "sil_subset": (c["metrics"]["subset"] or {}).get("sil"),
                               "db_subset": (c["metrics"]["subset"] or {}).get("db"),
                               "ch_subset": (c["metrics"]["subset"] or {}).get("ch"),
                               "sil_all": (c["metrics"]["all"] or {}).get("sil"),
                               "db_all": (c["metrics"]["all"] or {}).get("db"),
                               "ch_all": (c["metrics"]["all"] or {}).get("ch")} for c in configs])
        tables = {"objects": t_obj, "assignments": t_assign, "clusters": t_clust, "metrics": t_met,
                  "combos": pd.DataFrame(payload["combos"])}
        for name, t in tables.items():
            t.to_csv(bi / f"{name}.csv", index=False)
        with sqlite3.connect(bi / "clustering.db") as con:
            for name, t in tables.items():
                t.to_sql(name, con, if_exists="replace", index=False)
            con.executescript("""
                CREATE VIEW IF NOT EXISTS v_comparison AS
                SELECT method, config_id, params, k, coverage, noise,
                       sil_subset, db_subset, ch_subset, sil_all, inertia
                FROM metrics;
                CREATE VIEW IF NOT EXISTS v_profiles AS
                SELECT m.method, c.config_id, c.cluster, c.semantic, c.size, c.share,
                       c.V1,c.V2,c.V3,c.V4,c.V5,c.V6,c.V7,c.V8,c.V9,c.V10,c.V11
                FROM clusters c JOIN metrics m ON c.config_id = m.config_id;""")
        print("BI-экспорт: bi/*.csv, bi/clustering.db")


if __name__ == "__main__":
    main()
