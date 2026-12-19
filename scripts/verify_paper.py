#!/usr/bin/env python3
"""Read-only checks for the paper. Uses only the Python standard library.

No trainer, model, bootstrap, group holdout, or sealed evaluator is called.
The default checks only read published files. --v2-alpha compares an optional
additional parameter summary without substituting it for the frozen record.
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from math import floor, isfinite
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
TABLES = ROOT / "docs" / "tables"
SOURCES = [
    ("v1", "v1_stratified_v1.1", "v1_test_v1.1", "v1", 636, 3),
    ("v2strat", "v2_stratified", "v2_test", "v2", 636, 1),
    ("v2group", "v2_group", "v2_group_test", "v2", 636, 1),
    ("v3", "v3_stratified", "v3_test", "v3", 636, 1),
    ("phonons", "v4_phonons_stratified", "phonons_v4_test", "v4", 1265, 1),
]

def check(ok, what):
    if not ok:
        raise ValueError(what)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def rows(f):
    with f.open(encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))

def read(f):
    return json.loads(f.read_text(encoding="utf-8-sig"))

def quantile(values, p):
    a = sorted(values)
    x = (len(a) - 1) * p
    i = floor(x)
    return a[i] + (x - i) * (a[min(i + 1,len(a)-1)] - a[i])

def fmt(value, places=3):
    return str(Decimal(str(value)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))

def archive(tag, seal_name, directory, prefix, n, repeat):
    sd = ROOT / "sealed" / seal_name
    seal = read(sd / "seal.json")
    sh = digest(sd / "seal.json")
    ledger = [json.loads(t) for t in (sd / "ledger.jsonl").read_text(encoding="utf-8-sig").splitlines() if t.strip()]
    check([x["event"] for x in ledger]==["seal_created","evaluation_started","final_evaluation"],tag+" ledger events")
    check(all(x["seal_sha256"] == sh for x in ledger),tag+" ledger digest")
    prereg = ROOT/"docs"/seal["prereg"].replace("\\","/").split("/")[-1]
    check(digest(prereg)==seal["prereg_sha256"],tag+" protocol digest")
    split = ROOT/"splits"/("splits_"+seal_name.split("_v1.1")[0])
    expect = {}
    for fold in range(5):
        path = split/f"fold_{fold}_test.csv"
        item = seal["folds"][path.name]
        check(digest(path)==item["sha256"],tag+" fold digest "+str(fold))
        test = rows(path)
        check(len(test)==item["n"],tag+" split count")
        for r in test:
            i = r["cif_id"]
            check(i not in expect,tag+" repeated ID")
            expect[i] = fold
    h = hashlib.sha256(",".join(map(str, sorted(map(int, expect)))).encode("ascii")).hexdigest()
    check(len(expect)==seal["n_unique"]==seal["n_test"]==n and h==seal["test_union_sha256"],tag+" union")
    folder = ROOT/"predictions"/directory
    manifest = read(folder/"eval_manifest.json")
    check(manifest["seal_sha256"]==sh,tag+" manifest")
    for key in ("predictions","metrics"):
        f = folder/f"{prefix}_test_{key}.csv"
        check(digest(f)==manifest[key+"_sha256"]==ledger[-1][key+"_sha256"],tag+" "+key+" digest")
    data = rows(folder/f"{prefix}_test_predictions.csv")
    check(len(data)==manifest.get("n_rows",manifest.get("n_prediction_rows")),tag+" rows")
    preds = defaultdict(lambda: defaultdict(dict))
    y = {}
    for row in data:
        i,m,seed = row["cif_id"],row["method"],row.get("seed","0")
        check(expect[i]==int(row["fold"]),tag+" fold ID")
        check(y.setdefault(i,float(row["target"]))==float(row["target"]),tag+" target")
        check(seed not in preds[m][i],tag+" duplicate within seed")
        preds[m][i][seed] = float(row["prediction"])
    final = {}
    for name, samples in preds.items():
        check(set(samples)==set(expect),tag+" prediction IDs")
        check(all(len(a)==repeat for a in samples.values()),tag+" seed rows")
        final[name] = {i:mean(a.values()) for i,a in samples.items()}
    print(f"{tag}: {len(expect)} IDs, 5 split hashes + protocol + log + prediction and metric hashes OK")
    return y,final,expect

def groups(y,fold=None):
    blocks = defaultdict(list)
    for i in y:
        blocks[fold[i] if fold else 0].append(i)
    ans = [list(y)]
    for q in (0.90,0.95):
        group = []
        for block in blocks.values():
            t = quantile([y[i] for i in block],q)
            group.extend(i for i in block if y[i]>t)
        ans.append(group)
    return ans

def mae(y,pred,selection):
    return [mean(abs(pred[i]-y[i]) for i in subset) for subset in selection]

def severe(y,pred):
    return sum(pred[i]-y[i] < -100 for i in y)

def hit(y,pred,k):
    def top(d):
        z=sorted(d,key=lambda x:(-d[x],int(x)))
        check(d[z[k-1]]!=d[z[k]],"tie across ranking cut")
        return set(z[:k])
    count=len(top(y)&top(pred))
    return [str(count),fmt(Decimal(count)/k,4),fmt(Decimal(count*len(y))/(k*k),2)]

def read_v2_alphas(path):
    """Accept both Huber keys used in v2. Ridge is a distinct parameter."""
    summary = read(path)
    check(isinstance(summary, dict), f"{path}: expected a v2 parameter object")
    outer = summary.get("outer")
    check(isinstance(outer, dict) and set(outer) == set("01234"),
          f"{path}: expected exactly five v2 outer folds, 0 through 4")
    values = []
    for fold in range(5):
        row = outer[str(fold)]
        context = f"{path}: v2 fold {fold}"
        check(isinstance(row, dict), context + " must be an object")
        keys = [k for k in ("selected_alpha", "selected_huber_alpha") if k in row]
        check(keys, context + " missing Huber alpha")
        for key in keys:
            value = row[key]
            check((type(value) is int or (isinstance(value, float) and isfinite(value)))
                  and value > 0,
                  f"{context}: invalid {key}")
        if len(keys) == 2:
            check(row[keys[0]] == row[keys[1]],
                  context + " conflicting selected_alpha and selected_huber_alpha")
        values.append(row[keys[0]])
    return values


def v2_ids(folder, fold, subset):
    path = folder / f"fold_{fold}_{subset}.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        ids = [r["cif_id"] for r in csv.DictReader(stream)]
    unique = set(ids)
    check(ids and all(ids) and len(unique) == len(ids),
          f"{path}: missing or repeated material ID")
    return unique


def check_v2_overlap():
    """Check split provenance using IDs only in the published v2 split files."""
    splits = ROOT / "splits"
    group = splits / "splits_v2_group"
    strat = splits / "splits_v2_stratified"
    seen, shared, counts = set(), set(), []
    for fold in range(5):
        test = v2_ids(group, fold, "test")
        train = v2_ids(group, fold, "train")
        val = v2_ids(group, fold, "val")
        check(test.isdisjoint(train | val | seen) and train.isdisjoint(val),
              f"v2 group fold {fold}: overlapping partitions or repeated test ID")
        seen.update(test)
        folder = splits / "splits_v2_inner" / f"outer_{fold}"
        inner = set()
        for j in range(4):
            block = v2_ids(folder, j, "val")
            check(inner.isdisjoint(block), f"v2 outer {fold}: repeated inner validation ID")
            inner.update(block)
        dev = v2_ids(strat, fold, "train") | v2_ids(strat, fold, "val")
        strat_test = v2_ids(strat, fold, "test")
        check(inner == dev and dev.isdisjoint(strat_test),
              f"v2 outer {fold}: stratified development IDs")
        check(test | train | val == dev | strat_test and len(test | train | val) == 636,
              f"v2 outer {fold}: inconsistent material universe")
        overlap = test & inner
        shared.update(overlap)
        counts.append(len(overlap))
    check(counts == [99, 107, 103, 103, 99] and len(shared) == 511 and len(seen) == 636,
          "v2 group-test / stratified inner-validation overlap differs from the paper")
    print(f"v2 group test vs. same-index stratified inner validation: "
          f"{counts}, {len(shared)}/{len(seen)} shared IDs. No within-group split overlap.")


def check_params(extra_v2=None):
    summary=rows(ART/"fold_choices.csv")
    configs=rows(ART/"archived_training_configs.csv")
    check(len(configs)==45,"config records")
    check(len(rows(ART/"v1_control_choices.csv"))==15,"v1 selections")
    check(len(summary)==5,"choices")
    v2 = read_v2_alphas(ART / "v2_inner_selected_alpha.json")
    if extra_v2 is not None:
        check(read_v2_alphas(extra_v2) == v2, "extra v2 Huber alphas differ from the archive")
        print("Additional v2 Huber alpha values agree with the frozen five-fold record.")
    for i,a in enumerate(summary):
        k=str(i)
        alpha=read(ART/"v3_inner_selected_alpha_3seed.json")["outer"][k]
        g=read(ART/"v3_gate/selection.json")[k]
        check(alpha["n_configs"]==12,"inner counts")
        check([float(a["v3_alpha_huber"]),float(a["v3_alpha_ridge"])]==[alpha["selected_huber_alpha"],alpha["selected_ridge_alpha"]]==[100,10 if i==0 else 100],"fold-specific alpha")
        for name in ("v2","v3"):
            check(int(a[name+"_epochs"])==read(ART/(name+"_inner_selected_epochs.json"))["outer"][k]["selected_epochs"],"epochs")
        check(a["fold"] == k and float(a["v2_alpha_huber"]) == v2[i], "v2 alpha")
        check(float(a["v3_threshold"])==g["score_threshold"] and not g["fallback_no_gate"],"gate threshold")
        for field in ("f","beta","clip"):
            check(float(a["v3_"+field])==g["chosen"][field],"gate setting")
    print("Fold parameters and training record counts OK")

def tables():
    data={cfg[0]:archive(*cfg) for cfg in SOURCES}
    t={1:[["evaluation","method","mae","top10pct_mae","top5pct_mae"]],
       2:[["method","mae","top10pct_mae","top5pct_mae","severe_count"]],
       3:[["method","mae","top10pct_mae","top5pct_mae","severe_count"]],
       4:[["method","hits32","P32_R32","EF32","hits64","P64_R64","EF64"]],
       5:[["method","mae","top10pct_mae","top5pct_mae","hits32","P32_R32","EF32"]]}
    for name,(y,preds,fold) in data.items():
        ph=name=="phonons"
        idx=groups(y,fold if ph else None)
        check([len(g) for g in idx]==([1265,130,65] if ph else [636,64,32]),name+" tail sizes")
        for m in (["baseline","huber","tail"] if ph else ["baseline","huber"]):
            a=[fmt(x) for x in mae(y,preds[m],idx)]
            if ph:
                t[5].append([m,*a,*hit(y,preds[m],32)])
                raw=rows(ROOT/"predictions/phonons_v4_test/v4_test_metrics.csv")
                r=[r for r in raw if r["method"]==m]
                check([fmt(mean(float(v[f]) for v in r)) for f in ("mae","top10_mae","top5_mae")]==a,"Stage 1 fold summaries")
            else:
                t[1].append([name,m,*a])
                if name!="v3":
                    folder=next(x[2] for x in SOURCES if x[0]==name)
                    d=read(ROOT/"frozen"/folder/"results.json")
                    check([fmt(d[k][m]["mae"]) for k in ["overall","top10","top5"]]==a,name+" frozen summary")
        if name=="v3":
            for m in ("baseline","huber","tail_global","tailgate"):
                t[2].append([m,*[fmt(x) for x in mae(y,preds[m],idx)],str(severe(y,preds[m]))])
                t[4].append([m,*hit(y,preds[m],32),*hit(y,preds[m],64)])
            q=groups(y,fold)
            check(list(map(len,q))==[636,65,35],"parallel fold quantile comparison")
            a,b=mae(y,preds["baseline"],q),mae(y,preds["huber"],q)
            check([fmt(b[j]-a[j],2) for j in [1,2]]==["6.87","14.94"],"foldwise contrast")
    panel=rows(ROOT/"screen/artifacts/panel_v2strat_oof_material.csv")
    y={r["cif_id"]:float(r["target"]) for r in panel}
    check(len(y)==len(panel)==636,"unique OOF IDs")
    idx=groups(y)
    check(list(map(len,idx))==[636,64,32],"OOF sizes")
    selector=read(ART/"grouped_selector/grouped_selector.json")
    oracle=read(ART/"oracle_v2/oracle_summary.json")["oracle_constrained"]["best"]
    check(oracle["lambda"]==0 and list(oracle["counts"][k] for k in ("baseline","huber","tail"))==[584,13,39],"oracle tie convention")
    check([sum(z["counts"][k] for z in selector["fold_details"]) for k in ("baseline","huber","tail")]==[84,487,65],"selector counts")
    for name,field in [("baseline","baseline"),("huber","huber"),("tail","ridge"),("oracle",None),("selector",None)]:
        if name=="oracle":
            d=oracle["metrics"]
        else:
            if name=="selector":
                pred={r["cif_id"]:float(r["pred_selector"]) for r in rows(ART/"grouped_selector/grouped_selector_predictions.csv")}
                d=selector["selector"]
            else:
                pred={r["cif_id"]:float(r["pred_"+field]) for r in panel}
                d=selector["methods"][name]
            check(set(pred)==set(y),"OOF alignment")
            check([fmt(x) for x in mae(y,pred,idx)]==[fmt(d[k]) for k in ("mae","top10_mae","top5_mae")],"OOF summary")
            check(severe(y,pred)==d["severe"],"OOF counts")
        t[3].append([name,*[fmt(d[k]) for k in ("mae","top10_mae","top5_mae")],str(d["severe"])])
    return t

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2-alpha", type=Path,
                        help="Also compare a separate v2 alpha summary against the archive")
    args = parser.parse_args()
    check_params(args.v2_alpha)
    check_v2_overlap()
    t=tables()
    for n,table in t.items():
        with (TABLES/f"table{n}.csv").open(encoding="utf-8-sig",newline="") as f:
            check(list(csv.reader(f))==table,f"table {n} is inconsistent")
        print(f"Table {n}: {len(table)-1} rows OK")
    print("PASS. Point estimates and records only. No training, CI resampling or model evaluation.")
if __name__=="__main__":
    main()
