"""Read-only P5 diagnostics: official train data + archived OOF predictions only."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
P3 = ROOT / "research/confirmation_p3"
P2 = ROOT / "research/campagne_01"
OUT = Path(__file__).resolve().parent


def load_oof(seed):
    t = pd.read_csv(ROOT / "data/train.csv")
    pred = np.full(len(t), np.nan)
    seen = np.zeros(len(t), dtype=np.int8)
    fold = np.full(len(t), -1, dtype=np.int8)
    for j in range(1, 6):
        with np.load(P3 / f"oof_{seed}_{j}.npz") as z:
            idx = z["idx"].astype(int)
            assert not seen[idx].any() and len(idx) == 1000
            pred[idx] = z["decote_net"]
            fold[idx] = j
            seen[idx] = 1
    assert seen.all() and np.isfinite(pred).all()
    return pred, fold


def load_net_value(seed=42):
    t = pd.read_csv(ROOT / "data/train.csv")
    value = np.full(len(t), np.nan)
    seen = np.zeros(len(t), dtype=np.int8)
    for j in range(1, 6):
        with np.load(P2 / f"decote_{seed}_{j}.npz") as z:
            idx = z["idx"].astype(int)
            assert not seen[idx].any()
            value[idx] = z["decote_net_prix"]
            seen[idx] = 1
    assert seen.all() and np.isfinite(value).all()
    return value


def grouped_summary(df, by, loss):
    rows = []
    temp = pd.DataFrame({"g": by, "abs_error": loss,
                         "discount": df.discount,
                         "prediction": df.prediction,
                         "price": df.price_norm,
                         "saving": df.saving_mad,
                         "money_error": df.money_error})
    for key, g in temp.groupby("g", dropna=False, observed=True):
        rows.append(dict(group=str(key), n=len(g), mae=g.abs_error.mean(),
            signed_error=(g.discount-g.prediction).mean(), median_target=g.discount.median(),
            median_prediction=g.prediction.median(), median_price=g.price.median(),
            median_saving=g.saving.median(), median_money_error=g.money_error.median(),
            share_total_abs_error=g.abs_error.sum()/loss.sum()))
    return rows


def main():
    t = pd.read_csv(ROOT / "data/train.csv")
    p731, f731 = load_oof(731)
    p1907, f1907 = load_oof(1907)
    assert np.array_equal(f731 >= 0, f1907 >= 0)
    p3pred = np.column_stack([p731, p1907]).mean(axis=1)
    e731 = t.discount.to_numpy(float) - p731
    e1907 = t.discount.to_numpy(float) - p1907
    e = (e731 + e1907) / 2
    # Mean line-wise loss across the two confirmed P3 protocols, not a new ensemble score.
    ae = (np.abs(e731) + np.abs(e1907)) / 2
    price = t.price_mad.to_numpy(float)
    price = np.where(price < 1000, price * 1000, price)
    t["price_norm"] = price
    savings = price * t.discount.to_numpy(float) / 100
    money_error = price * ae / 100
    net_value = load_net_value(42)
    predicted_gap = 100 * (price-net_value) / price
    work = t.copy()
    work["prediction"] = p3pred
    work["residual"] = e
    work["abs_error"] = ae
    work["price_norm"] = price
    work["saving_mad"] = savings
    work["money_error"] = money_error
    work["net_value_oof"] = net_value
    work["estimated_gap_oof"] = predicted_gap

    summary = {
        "n": len(t), "mae_p3_oof_mean_two_partitions": float(ae.mean()),
        "mae_partition_731": float(np.abs(t.discount.to_numpy()-p731).mean()),
        "mae_partition_1907": float(np.abs(t.discount.to_numpy()-p1907).mean()),
        "target_std": float(t.discount.std()),
        "residual_mean": float(e.mean()),
        "residual_median": float(np.median(e)),
        "p90_abs_error": float(np.quantile(ae,.90)),
        "p95_abs_error": float(np.quantile(ae,.95)),
        "p99_abs_error": float(np.quantile(ae,.99)),
        "top_1pct_error_share": float(ae[np.argsort(ae)[-50:]].sum()/ae.sum()),
        "top_5pct_error_share": float(ae[np.argsort(ae)[-250:]].sum()/ae.sum()),
        "mean_asking_price_normalized": float(price.mean()),
        "median_asking_price_normalized": float(np.median(price)),
        "mean_realized_saving_mad": float(savings.mean()),
        "median_realized_saving_mad": float(np.median(savings)),
        "mean_abs_money_error_mad": float(money_error.mean()),
        "median_abs_money_error_mad": float(np.median(money_error)),
        "net_price_oof_42_mae_mad": float(np.mean(np.abs(net_value-price*(1-t.discount.to_numpy()/100)))),
        "net_price_oof_42_mae_pct_asking": float(np.mean(np.abs(net_value-price*(1-t.discount.to_numpy()/100))/price*100)),
        "net_price_oof_42_median_abs_pct_asking": float(np.median(np.abs(net_value-price*(1-t.discount.to_numpy()/100))/price*100)),
    }
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf8")

    # Stability of difficult rows between the two archived OOF protocols.
    rank731, rank1907 = np.abs(e731), np.abs(e1907)
    top731, top1907 = set(np.argsort(rank731)[-250:]), set(np.argsort(rank1907)[-250:])
    disagreement = np.abs(p731-p1907)
    stability = dict(
        spearman_error_correlation=float(pd.Series(rank731).corr(pd.Series(rank1907),method="spearman")),
        top_5pct_overlap=int(len(top731 & top1907)),
        top_5pct_jaccard=float(len(top731 & top1907)/len(top731 | top1907)),
        median_prediction_disagreement=float(np.median(disagreement)),
        p90_prediction_disagreement=float(np.quantile(disagreement,.9)),
        mean_disagreement_top_5pct_error=float(np.mean(disagreement[np.argsort(ae)[-250:]])),
        mean_disagreement_other=float(np.mean(disagreement[np.argsort(ae)[:-250]])),
    )
    (OUT/"residual_stability.json").write_text(json.dumps(stability,indent=2),encoding="utf8")

    # Error slices are descriptive; no threshold is selected or fitted.
    error_rows=[]
    for name, mask in {
        "all": np.ones(len(t),bool), "firm": t.price_firm.eq(1).to_numpy(),
        "negotiable": t.price_firm.eq(0).to_numpy(), "dealer_negotiable": (t.price_firm.eq(0)&t.seller_type.eq("dealer")).to_numpy(),
        "private_negotiable": (t.price_firm.eq(0)&t.seller_type.eq("private")).to_numpy(),
        "old_negotiable": (t.price_firm.eq(0)&t.reg_year.le(2011)).to_numpy(),
        "old_negotiable_missing_km": (t.price_firm.eq(0)&t.reg_year.le(2011)&t.km.isna()).to_numpy(),
        "negotiable_missing_km": (t.price_firm.eq(0)&t.km.isna()).to_numpy(),
        "version_missing": t.version.isna().to_numpy(),
        "high_error_top_5pct": ae>=np.quantile(ae,.95),
    }.items():
        if not mask.any(): continue
        error_rows.append(dict(group=name,n=int(mask.sum()),mae=float(ae[mask].mean()),
            median_abs_error=float(np.median(ae[mask])), mean_signed_error=float(e[mask].mean()),
            median_target=float(np.median(t.discount.to_numpy()[mask])),
            mean_target=float(t.discount.to_numpy()[mask].mean()),
            mean_price=float(price[mask].mean()), mean_money_error=float(money_error[mask].mean()),
            share_total_abs_error=float(ae[mask].sum()/ae.sum())))
    pd.DataFrame(error_rows).to_csv(OUT/"residual_segments.csv",index=False,float_format="%.6f")

    # Quantile bins defined by feature values only, not chosen against outcomes.
    for field, vals, labels in [
        ("asking_price",price,None),
        ("oof_estimated_discount_gap",predicted_gap,None),
        ("oof_expected_net_price",net_value,None),
        ("seller_ad_count",t.seller_n_ads.to_numpy(float),None),
        ("seller_tenure_months",t.seller_since_months.to_numpy(float),None),
    ]:
        try: bins=pd.qcut(vals,5,duplicates="drop")
        except ValueError: continue
        rows=grouped_summary(work,bins,ae)
        for r in rows: r["feature"]=field
        pd.DataFrame(rows).to_csv(OUT/f"residual_by_{field}.csv",index=False,float_format="%.6f")

    price_tiers=[]
    for (seller,firm), sub in work[work.price_firm.eq(0)].groupby(["seller_type","price_firm"]):
        bins=pd.qcut(sub.price_norm,5,duplicates="drop")
        for b,g in sub.groupby(bins,observed=True):
            price_tiers.append(dict(seller_type=seller,price_firm=int(firm),price_bin=str(b),n=len(g),
                price_median=float(g.price_norm.median()),mae=float(g.abs_error.mean()),
                bias=float(g.residual.mean()),target_median=float(g.discount.median()),
                km_missing_share=float(g.km.isna().mean()),old_share=float((g.reg_year<=2011).mean()),
                share_total_abs_error=float(g.abs_error.sum()/ae.sum())))
    pd.DataFrame(price_tiers).to_csv(OUT/"residual_by_price_seller.csv",index=False,float_format="%.6f")

    # Monetary amount concentration and rounding grids. Values are implied by
    # official price x discount; 1/2 MAD tolerances avoid a tautological grid test.
    money_rows=[]
    for population, mask in [("all",np.ones(len(t),bool)),("negotiable",t.price_firm.eq(0).to_numpy()),
                             ("dealer_negotiable",(t.price_firm.eq(0)&t.seller_type.eq("dealer")).to_numpy()),
                             ("private_negotiable",(t.price_firm.eq(0)&t.seller_type.eq("private")).to_numpy())]:
        v=savings[mask]
        nz=v[v>0]
        row=dict(population=population,n=int(mask.sum()),nonzero_n=int(len(nz)),mean=float(v.mean()),median=float(np.median(v)),
                 p75=float(np.quantile(v,.75)),p90=float(np.quantile(v,.9)),p95=float(np.quantile(v,.95)),
                 p99=float(np.quantile(v,.99)),zero_share=float(np.mean(v==0)))
        for grid in (10,50,100,500,1000):
            dist=np.abs(nz-grid*np.round(nz/grid))
            row[f"nonzero_within_1MAD_of_{grid}_grid"]=float(np.mean(dist<=1))
            row[f"nonzero_within_2MAD_of_{grid}_grid"]=float(np.mean(dist<=2))
            row[f"nonzero_within_5MAD_of_{grid}_grid"]=float(np.mean(dist<=5))
        money_rows.append(row)
    pd.DataFrame(money_rows).to_csv(OUT/"monetary_amounts.csv",index=False,float_format="%.6f")

    # Permute the pairing of the observed price and target margins. This is a
    # descriptive null for price-discount association, not a model validation.
    rng=np.random.default_rng(5150)
    discount=t.discount.to_numpy(float)
    round_rows=[]
    for grid in (50,100,500):
        observed_amount=price*discount/100
        obs_mask=observed_amount>0
        obs=float(np.mean(np.abs(observed_amount[obs_mask]-grid*np.round(observed_amount[obs_mask]/grid))<=1))
        sims=np.empty(1000)
        for b in range(len(sims)):
            shuffled=rng.permutation(discount)
            amount=price*shuffled/100
            nz=amount>0
            sims[b]=np.mean(np.abs(amount[nz]-grid*np.round(amount[nz]/grid))<=1)
        round_rows.append(dict(grid_MAD=grid,observed_fraction=obs,
            permutation_mean=float(sims.mean()),permutation_p95=float(np.quantile(sims,.95)),
            empirical_one_sided_p=float((1+(sims>=obs).sum())/(1+len(sims))),
            permutations=len(sims)))
    pd.DataFrame(round_rows).to_csv(OUT/"rounding_permutation.csv",index=False,float_format="%.6f")

    seller_gap=[]
    for (seller,firm), sub in work.groupby(["seller_type","price_firm"],dropna=False):
        if len(sub)<100: continue
        bins=pd.qcut(sub.estimated_gap_oof,5,duplicates="drop")
        for b,g in sub.groupby(bins,observed=True):
            seller_gap.append(dict(seller_type=seller,price_firm=int(firm),gap_bin=str(b),n=len(g),
                mae=float(g.abs_error.mean()),bias=float(g.residual.mean()),
                target_median=float(g.discount.median()),gap_median=float(g.estimated_gap_oof.median()),
                price_median=float(g.price_norm.median()),share_total_abs_error=float(g.abs_error.sum()/ae.sum())))
    pd.DataFrame(seller_gap).to_csv(OUT/"residual_by_seller_gap.csv",index=False,float_format="%.6f")

    # Error-tail characteristics without listing row identifiers.
    tail = work.assign(_rank=ae).nlargest(250,"_rank")
    tail_rows=[]
    for label, d in [("all",work),("top_5pct_error",tail)]:
        tail_rows.append(dict(group=label,n=len(d),mae=float(d.abs_error.mean()),
            target_median=float(d.discount.median()),pred_median=float(d.prediction.median()),
            target_zero_share=float((d.discount==0).mean()),target_le_03_share=float((d.discount<=.3).mean()),
            target_ge_15_share=float((d.discount>=15).mean()),dealer_share=float((d.seller_type=="dealer").mean()),
            firm_share=float((d.price_firm==1).mean()),km_missing_share=float(d.km.isna().mean()),
            old_share=float((d.reg_year<=2011).mean()),version_missing_share=float(d.version.isna().mean()),
            mean_price=float(d.price_norm.mean()),median_price=float(d.price_norm.median()),
            mean_saving=float(d.saving_mad.mean()),median_saving=float(d.saving_mad.median()),
            mean_money_error=float(d.money_error.mean()),median_predicted_gap=float(d.estimated_gap_oof.median())))
    pd.DataFrame(tail_rows).to_csv(OUT/"error_tail.csv",index=False,float_format="%.6f")

    # Exact duplicated feature signatures and repeat observations by seller.
    sig=[c for c in t.columns if c not in ("id","discount","n_messages")]
    dup = t.duplicated(sig,keep=False)
    dup_rows=[]
    for label,mask in [("all",np.ones(len(t),bool)),("exact_feature_duplicate",dup)]:
        if not mask.any(): continue
        x=t.loc[mask].copy(); x["ae"]=ae[mask]
        dup_rows.append(dict(group=label,n=len(x),unique_signatures=int(x[sig].drop_duplicates().shape[0]),
           mean_target=float(x.discount.mean()),median_target=float(x.discount.median()),
           mean_abs_error=float(x.ae.mean()),repeat_sellers=int(x.seller_id.nunique())))
    pd.DataFrame(dup_rows).to_csv(OUT/"duplicate_signatures.csv",index=False,float_format="%.6f")

    # Quasi-duplicate vehicle cohorts and repeated seller listings, descriptive only.
    rep_rows=[]
    for label,keys in [
        ("vehicle_make_model_year_engine_fuel_gearbox",["make","model","reg_year","engine_l","fuel","gearbox"]),
        ("vehicle_make_model_year_engine_price",["make","model","reg_year","engine_l","price_norm"]),
        ("seller_vehicle_year_price",["seller_id","make","model","reg_year","price_norm"]),
    ]:
        sizes=t.groupby(keys,dropna=False).size()
        repeated=sizes[sizes>1]
        g=t.groupby(keys,dropna=False).discount.std().dropna()
        rep_rows.append(dict(signature=label,rows_in_repeated_groups=int(repeated.sum()),
            repeated_groups=int(len(repeated)),median_within_group_discount_sd=float(g[g.index.isin(repeated.index)].median()) if len(repeated) else np.nan))
    pd.DataFrame(rep_rows).to_csv(OUT/"vehicle_repeatability.csv",index=False,float_format="%.6f")

    # Seller policy and price/estimated value interactions, aggregated descriptively.
    inter=[]
    for (seller,firm),ix in t.groupby(["seller_type","price_firm"],dropna=False).groups.items():
        m=np.asarray(list(ix),int)
        inter.append(dict(seller_type=seller,price_firm=int(firm),n=len(m),
            target_median=float(np.median(t.discount.to_numpy()[m])),
            zero_share=float(np.mean(t.discount.to_numpy()[m]==0)),
            le03_share=float(np.mean(t.discount.to_numpy()[m]<=.3)),
            residual_mae=float(ae[m].mean()),residual_bias=float(e[m].mean()),
            price_median=float(np.median(price[m])),estimated_net_price_median=float(np.median(net_value[m])),
            estimated_gap_median=float(np.median(predicted_gap[m])),
            money_error_median=float(np.median(money_error[m]))))
    pd.DataFrame(inter).to_csv(OUT/"seller_price_interactions.csv",index=False,float_format="%.6f")

    # Repeated professional sellers: is target volatility associated with model error?
    seller_rows=work[work.seller_type.eq("dealer")].groupby("seller_id").agg(
        n=("discount","size"), target_sd=("discount","std"),
        target_median=("discount","median"), residual_mae=("abs_error","mean"),
        residual_sd=("residual","std"), residual_bias=("residual","mean"),
        median_gap=("estimated_gap_oof","median"))
    seller_rows=seller_rows[seller_rows.n>=5].copy()
    if len(seller_rows)>=20:
        seller_rows["volatility_quartile"]=pd.qcut(seller_rows.target_sd,4,duplicates="drop")
        sv=seller_rows.groupby("volatility_quartile",observed=True).agg(
            sellers=("n","size"),ads=("n","sum"),target_sd_median=("target_sd","median"),
            residual_mae_mean=("residual_mae","mean"),residual_sd_median=("residual_sd","median"),
            residual_bias_mean=("residual_bias","mean"),gap_median=("median_gap","median")).reset_index()
        sv.to_csv(OUT/"seller_volatility.csv",index=False,float_format="%.6f")
        (OUT/"seller_volatility_summary.json").write_text(json.dumps({
            "seller_count_n_ge_5":int(len(seller_rows)),"ads_n_ge_5":int(seller_rows.n.sum()),
            "corr_target_sd_residual_mae":float(seller_rows.target_sd.corr(seller_rows.residual_mae)),
            "corr_target_sd_residual_sd":float(seller_rows.target_sd.corr(seller_rows.residual_sd)),
        },indent=2),encoding="utf8")

    print(json.dumps(summary,indent=2))
    print(pd.DataFrame(error_rows).to_string(index=False))
    print(pd.DataFrame(tail_rows).to_string(index=False))
    print(pd.DataFrame(inter).to_string(index=False))


if __name__ == "__main__":
    main()
