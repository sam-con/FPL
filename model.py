"""Deterministic team-strength estimation and Poisson forecasts.

The workbook baseline has no scoring multiplier. The adjusted method fits
relative attack/concession strengths to the blended match observations using a
weighted Poisson quasi-likelihood; fractional xG is not a Poisson count.
"""
from dataclasses import dataclass, asdict
from itertools import product
from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import xlogy

@dataclass(frozen=True)
class Settings:
    xg_weight: float = 0.89230114
    home_advantage: float = 0.13441854
    half_life: float | None = None
    opponent_adjusted: bool = False
    prior_matches: float = 3.0

    def __post_init__(self):
        if not 0 <= self.xg_weight <= 1 or not 0 <= self.home_advantage <= .5:
            raise ValueError("Invalid xG weight or home advantage.")
        if self.half_life is not None and self.half_life <= 0:
            raise ValueError("Half-life must be positive or None.")
        if self.prior_matches < 0:
            raise ValueError("Regularization must be nonnegative.")

    def dict(self):
        return asdict(self)


def load_settings(path=None):
    path=Path(path) if path else Path(__file__).resolve().parents[1]/"model_settings.json"
    return Settings(**json.loads(path.read_text())) if path.exists() else Settings()


def _observations(matches, team_ids, settings):
    """One shared recency weight per fixture, from both teams' match ages."""
    m = matches.sort_values(["kickoff_time", "fixture_id"]).reset_index(drop=True).copy()
    ids = {t: i for i, t in enumerate(team_ids)}
    h = m.home_team_id.map(ids).to_numpy(dtype=int)
    a = m.away_team_id.map(ids).to_numpy(dtype=int)
    if len(m) == 0:
        raise ValueError("At least one validated completed match is required.")
    goals = m[["home_goals","away_goals"]].to_numpy(float)
    xg = m[["home_xg","away_xg"]].to_numpy(float)
    if not np.isfinite(goals).all() or not np.isfinite(xg).all() or (xg < 0).any():
        raise ValueError("Model input has missing/invalid goal statistics.")
    y = (1-settings.xg_weight)*goals + settings.xg_weight*xg
    G, B = float(goals.mean()), float(y.mean())
    if min(G, B) <= 0:
        raise ValueError("Goal baseline must be positive; wait for more matches.")
    count = np.zeros(len(ids), dtype=int)
    w = np.ones(len(m))
    if settings.half_life is not None:
        for k in range(len(m)-1,-1,-1):
            age = (count[h[k]] + count[a[k]])/2
            w[k] = 2 ** (-age/settings.half_life)
            count[h[k]] += 1
            count[a[k]] += 1
    return m, h, a, goals, xg, y, G, B, w


def fit_strengths(matches: pd.DataFrame, teams: pd.DataFrame, settings: Settings):
    """Return per-team attack/concession ratings and fixed league baselines.

    A concession rating > 1 indicates a weaker defense. The opponent-adjusted
    ratings each have arithmetic mean 1 across clubs for identification.
    """
    t = teams[["team_id","team_code","team_name"]].drop_duplicates("team_id").sort_values("team_id").reset_index(drop=True)
    ids = t.team_id.tolist()
    n = len(ids)
    m,h,a,goals,xg,y,G,B,w = _observations(matches, ids, settings)
    scorer = np.r_[h,a]
    conceder = np.r_[a,h]
    observed = np.r_[y[:,0],y[:,1]]
    weights = np.r_[w,w]
    ones = np.ones(len(scorer))
    counts = np.bincount(scorer, minlength=n)
    denom = np.bincount(scorer, weights=weights, minlength=n)
    raw_attack = np.divide(np.bincount(scorer, weights=weights*observed, minlength=n),
                           denom, out=np.full(n,B), where=denom>0)/B
    raw_conceded = np.divide(np.bincount(conceder, weights=weights*observed, minlength=n),
                             denom, out=np.full(n,B), where=denom>0)/B
    attack, conceded = raw_attack.copy(), raw_conceded.copy()
    converged = True
    h_effect = min(settings.home_advantage, .95*G) # protects sparse early-season fits
    if settings.opponent_adjusted:
        venue = np.r_[np.full(len(m),B*(G+h_effect)/G),
                      np.full(len(m),B*(G-h_effect)/G)]
        ridge = settings.prior_matches*B

        def normalize(z):
            q = np.exp(z-z.max())
            return q/q.mean()

        def objective(z):
            aa, dd = normalize(z[:n]), normalize(z[n:])
            mu = venue * aa[scorer]*dd[conceder]
            residual = weights*(mu-observed)
            loss = np.sum(weights*(mu-observed*np.log(mu)))
            ga = np.bincount(scorer, weights=residual, minlength=n)
            gd = np.bincount(conceder, weights=residual, minlength=n)
            ga -= ga.sum()*aa/n
            gd -= gd.sum()*dd/n
            za, zd = z[:n]-z[:n].mean(), z[n:]-z[n:].mean()
            loss += .5*ridge*(za@za+zd@zd)
            return float(loss), np.r_[ga+ridge*za,gd+ridge*zd]

        init = np.log(np.clip(np.r_[attack,conceded],.15,6))
        result = minimize(objective,init,jac=True,method="L-BFGS-B",
                          bounds=[(-3,3)]*(2*n), options={"maxiter":200,"ftol":1e-10})
        if not result.success:
            raise RuntimeError(f"Opponent-adjusted optimization failed: {result.message}")
        attack, conceded = normalize(result.x[:n]), normalize(result.x[n:])
        converged = bool(result.success)
    # Neutral league rates for diagnostics. Positive defensive strength is better.
    xgf = np.r_[xg[:,0],xg[:,1]]
    gf = np.r_[goals[:,0],goals[:,1]]
    t["played"] = counts
    t["raw_goals_for"] = np.divide(np.bincount(scorer,weights=gf,minlength=n),counts,out=np.zeros(n),where=counts>0)
    t["raw_goals_against"] = np.divide(np.bincount(conceder,weights=gf,minlength=n),counts,out=np.zeros(n),where=counts>0)
    t["raw_xg"] = np.divide(np.bincount(scorer,weights=xgf,minlength=n),counts,out=np.zeros(n),where=counts>0)
    t["raw_xga"] = np.divide(np.bincount(conceder,weights=xgf,minlength=n),counts,out=np.zeros(n),where=counts>0)
    t["raw_attack"] = raw_attack
    t["raw_concession"] = raw_conceded
    t["attack"] = attack
    t["concession"] = conceded
    t["defense"] = 1/np.maximum(conceded,1e-8)
    ess = np.divide(denom**2,np.bincount(scorer,weights=weights**2,minlength=n),
                    out=np.zeros(n),where=denom>0)
    t["effective_matches"] = ess
    return t, {"goal_baseline":G,"blend_baseline":B,"home_advantage":h_effect,
               "matches":len(m),"converged":converged}


def project(fixtures, ratings, baseline, season=None):
    """One row per team/fixture. Future DGWs are intentionally two rows."""
    strengths = ratings.set_index("team_id")
    output = []
    G,h = baseline["goal_baseline"],baseline["home_advantage"]
    for f in fixtures.itertuples(index=False):
        if f.home_team_id not in strengths.index or f.away_team_id not in strengths.index:
            continue
        home,away = strengths.loc[f.home_team_id],strengths.loc[f.away_team_id]
        lx = (G+h)*home.attack*away.concession
        ly = (G-h)*away.attack*home.concession
        for own,opp,venue,xg,xga,g,ga in (
            (home,away,"H",lx,ly,getattr(f,"home_goals",None),getattr(f,"away_goals",None)),
            (away,home,"A",ly,lx,getattr(f,"away_goals",None),getattr(f,"home_goals",None))):
            output.append(dict(season=season or getattr(f,"season",""), fixture_id=int(f.fixture_id),
                gameweek=f.gameweek,kickoff_time=f.kickoff_time,team_id=int(own.name),
                team_code=own.team_code,team_name=own.team_name,opponent_id=int(opp.name),
                opponent_code=opp.team_code,venue=venue,xg=float(xg),xga=float(xga),
                clean_sheet=float(np.exp(-xga)),attack=float(own.attack),
                opponent_concession=float(opp.concession),opponent_attack=float(opp.attack),
                concession=float(own.concession),actual_goals=g,actual_ga=ga,
                goal_baseline=G,home_advantage=h))
    return pd.DataFrame(output,columns=["season","fixture_id","gameweek","kickoff_time",
        "team_id","team_code","team_name","opponent_id","opponent_code","venue","xg","xga",
        "clean_sheet","attack","opponent_concession","opponent_attack","concession","actual_goals","actual_ga","goal_baseline","home_advantage"])


def eligible_history(matches, cutoff):
    """Only completed matches likely to have concluded before the deadline.

    Historical datasets lack result-publication timestamps; kickoff+3h is a
    conservative proxy. Live snapshots use completed/validated matches too.
    """
    return matches.loc[pd.to_datetime(matches.kickoff_time,utc=True)+pd.Timedelta(hours=3) <= cutoff]


def rolling_backtest(matches, teams, settings, season, min_matches=50, last_n=None):
    preds=[]
    groups=list(matches.dropna(subset=["gameweek"]).groupby("gameweek",sort=True))
    # Last N evaluated GWs (including eligible earlier training matches).
    if last_n is not None:
        groups=groups[-last_n:]
    for gw, test in groups:
        # Avoid scoring partially finalized gameweeks (including double gameweeks).
        if "data_checked" in test and not test.data_checked.all():
            continue
        dates=pd.to_datetime(test.kickoff_time,utc=True)
        deadlines=pd.to_datetime(test.get("deadline_time",pd.Series(dtype=str)),utc=True,errors="coerce").dropna()
        cutoff=deadlines.min() if len(deadlines) else dates.min()-pd.Timedelta(minutes=90)
        if pd.isna(cutoff):
            continue
        hist=eligible_history(matches,cutoff)
        if len(hist)<min_matches:
            continue
        # Never train on any fixture scored in this forecast batch.
        hist=hist.loc[~hist.fixture_id.isin(test.fixture_id)]
        if len(hist)<min_matches:
            continue
        r,b=fit_strengths(hist,teams,settings)
        p=project(test,r,b,season)
        p["forecast_cutoff"]=cutoff.isoformat()
        p["training_matches"]=len(hist)
        preds.append(p)
    return pd.concat(preds,ignore_index=True) if preds else pd.DataFrame()


def attach_odds(projections, odds):
    """Match fixture-level market rows first. Team/GW-only odds are used only
    for unambiguous single-fixture gameweeks. Never interpret DGW odds as a match.
    """
    p=projections.copy()
    p["market_cs"]=np.nan
    if p.empty or odds is None or odds.empty:
        return p
    keys=["season","gameweek","team_code"]
    lookup=odds.copy()
    lookup["fixture_id"]=pd.to_numeric(lookup["fixture_id"],errors="coerce")
    lookup["probability"]=pd.to_numeric(lookup["probability"],errors="coerce")
    lookup=lookup.loc[lookup.probability.gt(0)&lookup.probability.lt(1)]
    counts=p.groupby(keys,dropna=False).fixture_id.transform("nunique")
    exact=lookup.dropna(subset=["fixture_id"]).drop_duplicates(keys+["fixture_id"],keep="last")
    general=lookup.loc[lookup.fixture_id.isna()].drop_duplicates(keys,keep="last")
    if not exact.empty:
        idx=pd.MultiIndex.from_frame(p[keys+["fixture_id"]])
        p["market_cs"]=exact.set_index(keys+["fixture_id"]).probability.reindex(idx).to_numpy()
    if not general.empty:
        idx=pd.MultiIndex.from_frame(p[keys])
        vals=general.set_index(keys).probability.reindex(idx).to_numpy()
        p["market_cs"]=p.market_cs.where(p.market_cs.notna(),np.where(counts.eq(1),vals,np.nan))
    return p


def evaluate(p, odds=None):
    if p.empty:
        return {"n":0}
    z=attach_odds(p,odds)
    z=z.dropna(subset=["actual_goals","actual_ga"])
    if z.empty:
        return {"n":0}
    mu=np.maximum(z.xg.to_numpy(float),1e-9)
    y=z.actual_goals.to_numpy(float)
    cs=(z.actual_ga.to_numpy(float)==0).astype(float)
    prob=np.clip(z.clean_sheet.to_numpy(float),1e-9,1-1e-9)
    markets=z.market_cs.notna()
    return {"n":len(z), "goal_mae":float(np.mean(abs(y-mu))),
        "poisson_deviance":float(2*np.mean(xlogy(y,np.maximum(y,1e-9)/mu)-(y-mu))),
        "cs_brier":float(np.mean((cs-prob)**2)),
        "cs_log_loss":float(-np.mean(cs*np.log(prob)+(1-cs)*np.log(1-prob))),
        "market_n":int(markets.sum()),
        "market_rmse":float(np.sqrt(np.mean((z.loc[markets,"market_cs"]-z.loc[markets,"clean_sheet"])**2))) if markets.any() else float("nan")}


def split_batches(p, fraction=.25):
    keys=p[["season","gameweek","forecast_cutoff"]].drop_duplicates().sort_values("forecast_cutoff")
    n=len(keys)
    if n<4:
        raise ValueError("At least four evaluated gameweeks are required for tuning.")
    cut=n-max(1,math.ceil(n*fraction))
    earlier=keys.iloc[:cut][["season","gameweek"]]
    later=keys.iloc[cut:][["season","gameweek"]]
    return p.merge(earlier,on=["season","gameweek"]),p.merge(later,on=["season","gameweek"])


def tuning_candidates(base):
    # Bounded, deliberately small grid. No market-specific tuning on 3 GWs.
    vals=list(product([.65,.89230114,1.0],[.08,.13441854,.20],[None,10.,20.]))
    for x,h,hl in vals:
        yield Settings(x,h,hl,base.opponent_adjusted,base.prior_matches)
