"""Appearance-conditional FPL points and transparent player parameters."""
from dataclasses import asdict, dataclass
from pathlib import Path
import io
import json
import numpy as np
import pandas as pd
from scipy.stats import poisson

from fpl.data import DATA
from fpl.model import project, fit_strengths, Settings

POSITION = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD", "1": "GK", "2": "DEF",
            "3": "MID", "4": "FWD", "GK": "GK", "GKP": "GK", "DEF": "DEF",
            "MID": "MID", "FWD": "FWD"}
GOAL_POINTS = {"GK": 10, "DEF": 6, "MID": 5, "FWD": 4}
CS_POINTS = {"GK": 4, "DEF": 4, "MID": 1, "FWD": 0}
DEFCON_THRESHOLD = {"DEF": 10, "MID": 12, "FWD": 12}
STATUS = {"a": "Available", "d": "Doubtful", "i": "Injured", "s": "Suspended",
          "u": "Unavailable", "n": "Not available"}
PARAMS = {
    "goal_points_per_team_goal": ("Goal + assist points per team goal", 0., 20.),
    "p60": ("60+ minutes per appearance", 0., 1.),
    "defcon_rate": ("Defcon qualification rate", 0., 1.),
    "concession_rate": ("Points deducted per team goal conceded", 0., 1.),
    "save_points_per_xga": ("Save points per team expected goal conceded", 0., 20.),
    # Retain the old meaning for existing manual overrides. Baseline GK saves
    # are subtracted before the separately projected saves component is added.
    "other_per_app": ("Other points per appearance (includes baseline GK saves)", -20., 30.),
}
OVERRIDE_COLS = ["season", "player_id", *PARAMS, "excluded_gameweeks"]
BASE_COMPONENTS = ["appearance_xp", "attack_xp", "cs_xp", "defcon_xp", "conceded_xp", "save_xp"]
# FPL scoring events not already covered by the base components.
EVENT_POINTS = {"yellow_only":-1, "red_cards":-3, "own_goals":-2,
                "penalties_saved":5, "penalties_missed":-2}
EVENT_COLUMNS = {"yellow_only":"yellow_card_xp", "red_cards":"red_card_xp",
                 "own_goals":"own_goal_xp", "penalties_saved":"penalty_save_xp",
                 "penalties_missed":"penalty_miss_xp"}
EVENT_COMPONENTS = ["bonus_xp", *EVENT_COLUMNS.values()]
COMPONENTS = [*BASE_COMPONENTS, "other_xp", *EVENT_COMPONENTS]
SCORING_MODELS = {"events":"Explicit FPL events · conditional bonus",
                  "residual":"Previous · historical Other"}
BONUS_STATES = [(0,0),(1,0),(0,1),(1,1)]
def scoring_components(model):
    return BASE_COMPONENTS+(EVENT_COMPONENTS if model=="events" else ["other_xp"])

LABELS = {"appearance_xp":"Appearance", "attack_xp":"Goals + assists", "cs_xp":"Clean sheets",
          "defcon_xp":"Defcon", "conceded_xp":"Concessions", "save_xp":"Saves",
          "other_xp":"Other (previous model)", "xp":"Total xP",
          "bonus_xp":"Bonus", "yellow_card_xp":"Yellow cards", "red_card_xp":"Red cards",
          "own_goal_xp":"Own goals", "penalty_save_xp":"Penalty saves",
          "penalty_miss_xp":"Penalty misses"}
FIELDS = ["n","m","sixty","gf","ga","att","xatt","txg","txga","hit","pen","other","savepts","save_n","total_points"]
KEEPER_MODELS = {"matchup": "Revised · opponent-adjusted save volume",
                 "legacy": "Legacy · saves per xGA"}

@dataclass(frozen=True)
class PlayerSettings:
    xg_weight: float = .75
    previous_weight: float = .50
    prior_matches: float = 5.
    save_weight: float = 1.
    keeper_model: str = "matchup"
    scoring_model: str = "events"

    def __post_init__(self):
        for key in ("xg_weight","previous_weight","save_weight"):
            val = getattr(self,key)
            if not np.isfinite(val) or not 0 <= val <= 1:
                raise ValueError(f"Invalid player setting {key}.")
        if not np.isfinite(self.prior_matches) or self.prior_matches < 0:
            raise ValueError("Player prior must be non-negative.")
        if self.keeper_model not in KEEPER_MODELS:
            raise ValueError("Unknown goalkeeper model.")
        if self.scoring_model not in SCORING_MODELS:
            raise ValueError("Unknown FPL scoring model.")

    def dict(self):
        return asdict(self)

def load_player_settings(path=None):
    path = Path(path) if path else Path(DATA).parent/"player_model_settings.json"
    return PlayerSettings(**json.loads(path.read_text())) if path.exists() else PlayerSettings()

def preceding_season(season):
    try:
        start=int(str(season).split("-")[0])-1
        return f"{start}-{str(start+1)[-2:]}"
    except (ValueError, TypeError):
        return None

def _base(players):
    if players.empty:
        return pd.DataFrame(columns=["player_id","player_code","team_id","player","name","pos","price","status","news","chance_next"])
    base=players.copy().drop_duplicates("player_id")
    base["pos"]=base.position.map(POSITION)
    base=base[base.pos.notna()].copy()
    for c in ("name","web_name","price","status","news","player_code"):
        if c not in base: base[c]=np.nan
    base["player"]=base.web_name.fillna(base.name).fillna(base.player_id.astype(str))
    def chance(raw):
        try: return json.loads(raw).get("chance_of_playing_next_round")
        except (TypeError, ValueError, AttributeError): return None
    base["chance_next"]=pd.to_numeric(base.get("raw_json",pd.Series(None,index=base.index)).map(chance),errors="coerce")
    base["news"]=base.news.fillna("")
    base["player_code"]=pd.to_numeric(base.player_code,errors="coerce")
    return base[["player_id","player_code","team_id","player","name","pos","price","status","news","chance_next"]]

def scoring_history(players, player_matches, matches):
    """Realized point components, no extrapolation. No zero-minute observations.

    Team exposures use the club actually represented in each historical fixture.
    The xG/xA calibration is done later, solely on the eligible training rows.
    """
    base=_base(players)
    need=["minutes","goals_scored","assists","clean_sheets","goals_conceded","total_points"]
    missing=set(need+["fixture_id","player_id","team_id"])-set(player_matches)
    if missing: raise ValueError(f"Player history missing fields: {sorted(missing)}")
    f=matches.copy()
    for k in ("home_xg","away_xg","gameweek","kickoff_time"):
        if k not in f: f[k]=np.nan
    f=f[["fixture_id","home_team_id","away_team_id","home_goals","away_goals","home_xg","away_xg","gameweek","kickoff_time"]]
    if f.fixture_id.duplicated().any() or player_matches.duplicated(["fixture_id","player_id"]).any():
        raise ValueError("Duplicate fixture/player rows. Refresh validated data first.")
    h=player_matches.drop(columns=["gameweek","kickoff_time","raw_json"],errors="ignore").merge(f,on="fixture_id",how="inner",validate="many_to_one")
    h=h.merge(base[["player_id","player_code","pos"]],on="player_id",how="inner",validate="many_to_one")
    for key in need+["expected_goals","expected_assists","saves","bonus","defensive_contribution","clearances_blocks_interceptions","tackles","recoveries","yellow_cards","red_cards","own_goals","penalties_saved","penalties_missed"]:
        h[key]=pd.to_numeric(h.get(key,pd.Series(np.nan,index=h.index)),errors="coerce")
    h=h[h.minutes.gt(0)].copy()
    derived=h.clearances_blocks_interceptions+h.tackles+np.where(h.pos.eq("DEF"),0,h.recoveries)
    h["dc"]=h.defensive_contribution.fillna(pd.Series(derived,index=h.index))
    h.loc[h.pos.eq("GK"),"dc"]=0.
    n_before=len(h)
    h=h.dropna(subset=[*need,"dc","home_goals","away_goals"])
    h=h[h.team_id.eq(h.home_team_id)|h.team_id.eq(h.away_team_id)].copy()
    home=h.team_id.eq(h.home_team_id)
    h["gf"]=np.where(home,h.home_goals,h.away_goals)
    h["ga"]=np.where(home,h.away_goals,h.home_goals)
    h["txg"]=np.where(home,h.home_xg,h.away_xg)
    h["txga"]=np.where(home,h.away_xg,h.home_xg)
    h["n"]=1.
    h["m"]=h.minutes.clip(0,90)/90
    h["sixty"]=h.minutes.ge(60).astype(float)
    h["att"]=h.goals_scored*h.pos.map(GOAL_POINTS)+3*h.assists
    h["cs"]=h.clean_sheets*h.pos.map(CS_POINTS)
    h["hit"]=(h.dc>=h.pos.map(DEFCON_THRESHOLD).fillna(np.inf)).astype(float)
    h["pen"]=np.where(h.pos.isin(["GK","DEF"]),np.floor(h.goals_conceded/2),0)
    h["other"]=h.total_points-(1+h.sixty)-h.att-h.cs-2*h.hit+h.pen
    # Preserve actual other points and separately count historical GK saves.
    h["save_valid"]=h.pos.eq("GK") & h.saves.notna() & h.saves.ge(0) & h.txga.notna() & h.txga.ge(0)
    h["savepts"]=np.where(h.save_valid,np.floor(h.saves.fillna(0)/3),0.)
    h["save_n"]=h.save_valid.astype(float)
    # A red card deduction subsumes yellow cards in the same appearance.
    # Missing event statistics are unknown, not observed zeros.
    h["yellow_only"]=h.yellow_cards.where(h.red_cards.eq(0),0.).where(h.red_cards.notna())
    h["attack_return"]=(h.goals_scored+h.assists).gt(0).astype(int)
    h["earned_cs"]=(h.clean_sheets.gt(0)&h.pos.ne("FWD")).astype(int)
    h["save_points_observed"]=np.floor(h.saves.where(h.saves.ge(0))/3).where(h.pos.eq("GK"),0.)
    # Audit only: never predict this residual or use it to fill missing events.
    actual_events=pd.DataFrame({k:h[k]*v for k,v in EVENT_POINTS.items()})
    actual_events["penalties_saved"]=actual_events.penalties_saved.where(h.pos.eq("GK"),0.)
    h["actual_unexplained"]=h.other-h.save_points_observed-h.bonus-actual_events.sum(axis=1,min_count=len(EVENT_POINTS))
    h["xg_valid"]=h[["expected_goals","expected_assists","txg"]].notna().all(axis=1)&h[["expected_goals","expected_assists","txg"]].ge(0).all(axis=1)
    h.attrs["skipped_rows"]=n_before-len(h)
    return h

def calibrated_history(h):
    """Convert Opta-style xA to historical FPL assists using position totals.

    Paired actual/expected rows are required for the calibration. If expected
    data is absent on one row, both numerator and denominator revert to actuals.
    """
    h=h.copy()
    valid=h[h.xg_valid]
    pa=valid.groupby("pos").agg(a=("assists","sum"),xa=("expected_assists","sum"))
    factor=pa.a.div(pa.xa.where(pa.xa.gt(0))).fillna(1.)
    h["xatt"]=h.expected_goals*h.pos.map(GOAL_POINTS)+3*h.expected_assists*h.pos.map(factor).fillna(1.)
    h["xatt"]=h.xatt.where(h.xg_valid,h.att)
    h["txg"]=h.txg.where(h.xg_valid,h.gf)
    h["txga"]=h.txga.where(h.save_valid,0.)
    return h

def previous_player_totals(previous):
    """Only stable FPL player codes, same position, at least five appearances."""
    if not previous or previous["players"].empty: return pd.DataFrame()
    h=calibrated_history(scoring_history(previous["players"],previous["player_matches"],previous["matches"]))
    h=h[h.player_code.gt(0)]
    # Exclude a code reused by multiple IDs (temporary/ambiguous mappings).
    valid=h.groupby("player_code").player_id.nunique()
    h=h[h.player_code.isin(valid[valid.eq(1)].index)]
    totals=h.groupby(["player_code","pos"])[FIELDS].sum()
    return totals[totals.n.ge(5)&totals.m.gt(0)].reset_index()

def _recent_form(base, player_matches, matches):
    """Count appearances in current club's latest five completed fixtures."""
    pm=player_matches[["player_id","fixture_id","minutes","team_id"]].copy()
    pm=pm[pd.to_numeric(pm.minutes,errors="coerce").gt(0)]
    f=matches.copy()
    if "kickoff_time" not in f: f["kickoff_time"]=pd.NaT
    if "gameweek" not in f: f["gameweek"]=np.nan
    f["kickoff_time"]=pd.to_datetime(f.kickoff_time,utc=True,errors="coerce")
    f=f.sort_values(["kickoff_time","fixture_id"],na_position="first")
    latest={}
    for team in base.team_id.unique():
        latest[team]=set(f.loc[f.home_team_id.eq(team)|f.away_team_id.eq(team),"fixture_id"].tail(5))
    lookup={pid:set(rows.fixture_id) for pid,rows in pm.groupby("player_id")}
    appearances=[len(lookup.get(pid,set())&latest.get(team,set())) for pid,team in zip(base.player_id,base.team_id)]
    count=[len(latest.get(team,set())) for team in base.team_id]
    played=pm.merge(f[["fixture_id","gameweek","kickoff_time"]],on="fixture_id",how="inner")
    last=played.sort_values(["kickoff_time","fixture_id"],na_position="first").drop_duplicates("player_id",keep="last").set_index("player_id")
    return pd.DataFrame({"player_id":base.player_id,"recent_apps":appearances,"recent_fixtures":count,
                         "last_app_gw":base.player_id.map(last.gameweek),
                         "last_app_date":base.player_id.map(last.kickoff_time)})

def fit_keeper_save_model(history, matches):
    """Fit team/opponent save counts from complete paired keeper observations."""
    if not {"fixture_id","team_id","pos","saves"}<=set(history) or len(matches)<20:
        return None
    g=history.loc[history.pos.eq("GK")].copy()
    if g.empty: return None
    g["saves"]=pd.to_numeric(g.saves,errors="coerce")
    g["valid_save"]=g.saves.notna() & np.isfinite(g.saves) & g.saves.ge(0)
    agg=g.groupby(["fixture_id","team_id"]).agg(saves=("saves","sum"),valid=("valid_save","all"))
    agg=agg.loc[agg.valid,["saves"]].reset_index()
    m=matches.merge(agg.rename(columns={"team_id":"home_team_id","saves":"home_saves"}),
                    on=["fixture_id","home_team_id"],validate="one_to_one")
    m=m.merge(agg.rename(columns={"team_id":"away_team_id","saves":"away_saves"}),
              on=["fixture_id","away_team_id"],validate="one_to_one")
    if len(m)<max(20,len(matches)*.8): return None
    # The attacking observation is saves forced from opposing keepers.
    m["home_goals"]=m.away_saves
    m["away_goals"]=m.home_saves
    m["home_xg"]=m.home_goals
    m["away_xg"]=m.away_goals
    if (m.home_goals.sum()+m.away_goals.sum())<=0: return None
    ids=sorted(set(matches.home_team_id)|set(matches.away_team_id))
    teams=pd.DataFrame({"team_id":ids,"team_code":[str(i) for i in ids],
                        "team_name":[str(i) for i in ids]})
    advantage=float(np.clip((m.home_goals.mean()-m.away_goals.mean())/2,0,.5))
    try:
        r,b=fit_strengths(m,teams,Settings(xg_weight=0.,home_advantage=advantage,
                                           opponent_adjusted=True,prior_matches=5.))
    except (ValueError,RuntimeError,FloatingPointError):
        return None
    return {"baseline":float(b["goal_baseline"]),"home_advantage":float(b["home_advantage"]),
            "attack":dict(zip(r.team_id.astype(int),r.attack.astype(float))),
            "concession":dict(zip(r.team_id.astype(int),r.concession.astype(float)))}

def keeper_save_forecasts(team_forecasts, model):
    """Team save-count means using the actual team and opponent of each fixture."""
    if model is None or team_forecasts.empty:
        return pd.Series(np.nan,index=team_forecasts.index,dtype=float)
    f=team_forecasts
    if "opponent_id" in f:
        opp=f.opponent_id
    elif {"team_code","opponent_code","team_id"}<=set(f):
        opp=f.opponent_code.map(f.drop_duplicates("team_code").set_index("team_code").team_id)
    else:
        return pd.Series(np.nan,index=f.index,dtype=float)
    base=model["baseline"]+np.where(f.venue.eq("H"),-model["home_advantage"],model["home_advantage"])
    return (base*opp.map(model["attack"])*f.team_id.map(model["concession"])).clip(lower=0.)

def expected_save_points(mean_saves):
    """E[floor(S/3)] for Poisson saves, using the tail-sum identity."""
    mu=np.asarray(mean_saves,dtype=float)
    flat=mu.reshape(-1)
    out=np.full(len(flat),np.nan)
    valid=np.isfinite(flat)&(flat>=0)
    if valid.any():
        upper=int(poisson.ppf(1-1e-12,flat[valid].max()))
        thresholds=np.arange(3,upper+4,3)
        out[valid]=poisson.sf(thresholds[None,:]-1,flat[valid,None]).sum(axis=1)
    return out.reshape(mu.shape)

def expected_concession_points(mean_goals):
    """Negative E[floor(G/2)] for Poisson goals."""
    mu=np.asarray(mean_goals,dtype=float)
    return -(mu/2+np.expm1(-2*mu)/4)

def _keeper_bonus_rates(z,h,prior):
    """Shrink bonus by clean-sheet state; residual excludes saves and bonus."""
    for col in ("keeper_bonus_cs","keeper_bonus_no_cs","keeper_other_residual"):
        z[col]=np.nan
    g=h.loc[h.pos.eq("GK") & h.minutes.ge(90) & h.save_valid & h.bonus.notna()].copy()
    if g.empty: return
    g["csbin"]=g.clean_sheets.gt(0)
    g["residual"]=g.other-g.savepts-g.bonus
    league=g.groupby("csbin").bonus.mean()
    if not {False,True}<=set(league.index): return
    records=g.groupby(["player_id","csbin"]).bonus.agg(["sum","count"])
    seen=z.player_id.isin(g.player_id)&z.pos.eq("GK")
    def shrink(tbl,avg):
        num=z.player_id.map(tbl["sum"]).fillna(0)+prior*avg
        den=z.player_id.map(tbl["count"]).fillna(0)+prior
        return num.div(den.where(den.gt(0))).fillna(avg).where(seen)
    for cs,col in [(False,"keeper_bonus_no_cs"),(True,"keeper_bonus_cs")]:
        z[col]=shrink(records.xs(cs,level="csbin"),float(league.loc[cs]))
    z["keeper_other_residual"]=shrink(g.groupby("player_id").residual.agg(["sum","count"]),g.residual.mean())

def _event_rates(z,h,prior):
    """Fit only observed scoring events; regularize toward position averages.

    Bonus uses four observed return states. Ten pseudo-appearances per state
    (or more if the configured prior is larger) suppress tiny-sample extremes.
    Cards and rare events are appearance rates; no mystery-points residual.
    """
    prior=max(10.,float(prior))
    cols=[]
    def shrink(frame, key, fallback):
        valid=frame.loc[frame[key].notna() & frame[key].ge(0) & np.isfinite(frame[key])]
        pos_mean=z.pos.map(valid.groupby("pos")[key].mean()).fillna(fallback)
        rec=valid.groupby("player_id")[key].agg(["sum","count"])
        return (z.player_id.map(rec["sum"]).fillna(0)+prior*pos_mean)/(z.player_id.map(rec["count"]).fillna(0)+prior)
    # Estimate composition of attacking returns; keep the existing projected
    # G+A point total, then convert to an event-count mean for bonus.
    g=h.groupby("player_id").goals_scored.sum()
    a=h.groupby("player_id").assists.sum()
    pg=h.groupby("pos").goals_scored.sum()
    pa=h.groupby("pos").assists.sum()
    pos_share=z.pos.map(pg/(pg+pa).replace(0,np.nan)).fillna(.5)
    z["goal_share"]=(z.player_id.map(g).fillna(0)+prior*pos_share)/(z.player_id.map(g).fillna(0)+z.player_id.map(a).fillna(0)+prior)
    z["points_per_return"]=3+(z.pos.map(GOAL_POINTS)-3)*z.goal_share
    cols+=["goal_share","points_per_return"]
    known=h.loc[h.bonus.between(0,3)]
    # For an unobserved position/state, use observed state data across
    # positions, not an unconditional mean that could invent state effects.
    for ar,cs in BONUS_STATES:
        state=known.loc[known.attack_return.eq(ar)&known.earned_cs.eq(cs)]
        fallback=float(state.bonus.mean()) if not state.empty else 0.
        key=f"bonus_{ar}{cs}"
        z[key]=shrink(state,"bonus",fallback).clip(0,3)
        cols.append(key)
    for key in EVENT_POINTS:
        rate=f"event_{key}"
        z[rate]=shrink(h,key,0.)
        if key=="penalties_saved":
            # Penalties faced are not recorded. A single save tells us very
            # little about future penalty opportunity or saving ability.
            # Pool observed saves per GK 90, then scale by appearance exposure.
            gk=h.loc[h.pos.eq("GK") & h.penalties_saved.notna() & h.penalties_saved.ge(0)]
            per90=gk.penalties_saved.sum()/gk.m.sum() if gk.m.sum()>0 else 0.
            z[rate]=(per90*z.keeper_minutes_share.fillna(0.)).where(z.pos.eq("GK"),0.)
        cols.append(rate)
    z["event_save_baseline"]=shrink(h.loc[h.pos.eq("GK")],"save_points_observed",0.).where(z.pos.eq("GK"),0.)
    # Historical save data (even if the xGA field is missing) can be used as
    # fallback. The old residual is never used as a substitute.
    cols.append("event_save_baseline")
    return cols

def rate_table(base, h, settings, previous_totals=None):
    """Estimate regularized rates from a pre-calibrated eligible history."""
    totals=h.groupby("player_id")[FIELDS].sum()
    pos_totals=h.groupby("pos")[FIELDS].sum()
    z=base.merge(totals,left_on="player_id",right_index=True,how="left")
    for k in FIELDS: z["pos_"+k]=z.pos.map(pos_totals[k])
    z["previous_apps"]=0
    prior=settings.prior_matches
    prev=previous_totals
    if prev is not None and not prev.empty:
        cols=["player_code","pos","n","m","att","xatt","gf","txg"]
        z=z.merge(prev[cols].rename(columns={k:"old_"+k for k in cols[2:]}),
                  on=["player_code","pos"],how="left",validate="many_to_one")
        z["previous_apps"]=z.old_n.fillna(0).astype(int)
    def div(a,b): return a.div(b.where(b.gt(0)))
    def pos_rate(num,den): return div(z["pos_"+num],z["pos_"+den])
    def ratio(num,den,exposure):
        a=z[num]+prior*pos_rate(num,exposure)
        b=z[den]+prior*pos_rate(den,exposure)
        return div(a,b)
    def attack_prior(key):
        pos=pos_rate(key,"m")
        if "old_"+key not in z: return pos
        old=div(z["old_"+key],z.old_m).fillna(pos)
        return (1-settings.previous_weight)*pos+settings.previous_weight*old
    w=settings.xg_weight
    num=(1-w)*(z.att+prior*attack_prior("att"))+w*(z.xatt+prior*attack_prior("xatt"))
    den=(1-w)*(z.gf+prior*attack_prior("gf"))+w*(z.txg+prior*attack_prior("txg"))
    z["goal_points_per_team_goal"]=div(num,den)
    z["p60"]=div(z.sixty,z.n)
    z["defcon_rate"]=ratio("hit","n","n")
    z["concession_rate"]=ratio("pen","ga","m")
    z["other_per_app"]=ratio("other","n","n")
    z["save_points_per_app"]=ratio("savepts","save_n","save_n")
    z["save_points_per_xga"]=ratio("savepts","txga","save_n")
    # Missing/incomplete keeper save history => keep combined Other as before.
    complete=z.pos.eq("GK")&z.save_n.eq(z.n)&z.save_points_per_xga.notna()&z.save_points_per_app.notna()
    z.loc[~complete,["save_points_per_xga","save_points_per_app"]]=0.
    z.loc[z.pos.eq("GK"),"defcon_rate"]=0.
    z.loc[~z.pos.isin(["GK","DEF"]),"concession_rate"]=0.
    z["appearances"]=z.n.fillna(0).astype(int)
    z["historical_ppg"]=div(z.total_points,z.n)
    z["save_split_available"]=complete
    z["previous_prior_used"]=(z.previous_apps.gt(0)&(settings.previous_weight>0)&(prior>0))
    z.loc[z.appearances.eq(0),list(PARAMS)]=np.nan
    z["save_weight"]=settings.save_weight
    z["keeper_model"]=settings.keeper_model
    z["keeper_minutes_share"]=div(z.m,z.n).clip(0.,1.)
    _keeper_bonus_rates(z,h,settings.prior_matches)
    event_cols=_event_rates(z,h,settings.prior_matches)
    z["scoring_model"]=settings.scoring_model
    return z[[*base.columns,"appearances","historical_ppg","previous_apps","previous_prior_used",
              "save_points_per_app","save_split_available","save_weight","keeper_model","keeper_minutes_share",
              "keeper_bonus_cs","keeper_bonus_no_cs","keeper_other_residual","scoring_model",*event_cols,*PARAMS]].copy()

def build_player_rates(players, player_matches, matches, prior=5., *, settings=None, previous=None, previous_totals=None, recent=True):
    if players.empty: return pd.DataFrame()
    settings=settings or PlayerSettings(prior_matches=prior)
    base=_base(players)
    raw=scoring_history(players,player_matches,matches)
    h=calibrated_history(raw)
    if previous_totals is None: previous_totals=previous_player_totals(previous)
    result=rate_table(base,h,settings,previous_totals)
    if recent:
        result=result.merge(_recent_form(base,player_matches,matches),on="player_id",validate="one_to_one")
    result["availability"]=result.status.map(STATUS).fillna("Unknown")
    result["unavailable"]=result.status.isin(["i","s","u","n"])|result.chance_next.eq(0)
    result.loc[result.chance_next.eq(0)&~result.status.isin(["i","s","u","n"]),"availability"]="0% next round"
    result["low_sample"]=result.appearances.lt(5)
    result.attrs["skipped_rows"]=raw.attrs.get("skipped_rows",0)
    result.attrs["event_coverage"]={k:int(raw[k].notna().sum()) for k in ["bonus",*EVENT_POINTS]}
    result.attrs["event_rows"]=len(raw)
    result.attrs["audit_rows"]=int(raw.actual_unexplained.notna().sum())
    result.attrs["audit_mismatches"]=int(raw.actual_unexplained.dropna().abs().gt(1e-7).sum())
    result.attrs["actual_fallback_rows"]=int((~raw.xg_valid).sum())
    result.attrs["keeper_save_model"]=fit_keeper_save_model(h,matches) if settings.keeper_model=="matchup" else None
    return result


def parse_overrides(frame):
    """CSV -> season/player-keyed dictionaries. Blank cells mean calculated."""
    if not {"season","player_id"}.issubset(frame.columns):
        raise ValueError("Overrides require season and player_id columns.")
    if frame.duplicated(["season","player_id"]).any():
        raise ValueError("Duplicate season/player override.")
    result = {}
    for row in frame.to_dict("records"):
        season = str(row["season"]).strip()
        pid = float(row["player_id"])
        if not season or season.lower()=="nan" or not np.isfinite(pid) or pid<=0 or pid!=int(pid):
            raise ValueError("Invalid season or player ID.")
        vals = {}
        for k,(_,lo,hi) in PARAMS.items():
            v = row.get(k)
            if pd.isna(v) or v=="":
                continue
            v = float(v)
            if not np.isfinite(v) or not lo<=v<=hi:
                raise ValueError(f"Invalid {k} for player {int(pid)} ({lo} to {hi}).")
            vals[k] = v
        excluded=row.get("excluded_gameweeks")
        if pd.notna(excluded) and str(excluded).strip():
            try:
                parts=[float(v.strip()) for v in str(excluded).split(";")]
                if not all(np.isfinite(v) and v==int(v) and 1<=v<=38 for v in parts): raise ValueError()
                vals["excluded_gameweeks"]=tuple(sorted(set(int(v) for v in parts)))
            except (ValueError, TypeError, OverflowError):
                raise ValueError(f"Invalid excluded gameweeks for player {int(pid)}; use semicolon-separated GW numbers.")
        if vals: result[(season,int(pid))] = vals
    return result


def override_frame(overrides):
    rows=[]
    for (s,p),v in sorted(overrides.items()):
        row={"season":s,"player_id":p,**v}
        row["excluded_gameweeks"]=";".join(map(str,v.get("excluded_gameweeks",())))
        rows.append(row)
    return pd.DataFrame(rows,columns=OVERRIDE_COLS)


def effective_rates(rates, overrides, season):
    r = rates.copy()
    if r.empty:
        return r
    r["overridden"] = False
    # Existing GK-specific numeric overrides retain their original meaning.
    for k in ("save_points_per_xga","concession_rate","other_per_app"):
        r["override_"+k]=False
    r["excluded_gameweeks"] = [() for _ in range(len(r))]
    for idx, player in r.iterrows():
        vals = overrides.get((str(season),int(player.player_id)),{})
        for k,v in vals.items():
            if k=="excluded_gameweeks":
                r.at[idx,k]=tuple(v)
                r.at[idx,"overridden"]=True
            if k in PARAMS:
                if k=="other_per_app" and player.get("scoring_model")=="events": continue
                r.at[idx,k] = v
                r.at[idx,"overridden"] = True
                if "override_"+k in r:
                    r.at[idx,"override_"+k]=True
    # These components never apply in these positions.
    r.loc[r.pos.eq("GK"),"defcon_rate"] = 0.
    r.loc[~r.pos.isin(["GK","DEF"]),"concession_rate"] = 0.
    r.loc[~r.pos.eq("GK"),"save_points_per_xga"] = 0.
    return r


def project_player_fixtures(rates, team_forecasts):
    """One conditional projection per player and fixture. Missing data stays NA."""
    if rates.empty or team_forecasts.empty:
        return pd.DataFrame()
    columns = ["fixture_id","gameweek","kickoff_time","team_id","team_code","opponent_code","venue","xg","xga","clean_sheet"]
    forecasts=team_forecasts[columns].copy()
    forecasts["keeper_team_saves"]=keeper_save_forecasts(team_forecasts,rates.attrs.get("keeper_save_model"))
    p = rates.merge(forecasts,on="team_id",how="inner",validate="many_to_many")
    return score_player_forecasts(p)

def score_player_forecasts(p):
    """Score rows already matched to the appropriate team and fixture."""
    if p.empty: return p
    p=p.copy()
    if "excluded_gameweeks" not in p: p["excluded_gameweeks"]=[() for _ in range(len(p))]
    p["appearance_xp"] = 1+p.p60
    p["attack_xp"] = p.goal_points_per_team_goal*p.xg
    p["cs_xp"] = p.pos.map(CS_POINTS)*p.p60*p.clean_sheet
    p["defcon_xp"] = 2*p.defcon_rate
    p["conceded_xp"] = -p.concession_rate*p.xga
    # The combined historical Other rate remains backwards compatible. Its
    # baseline save points are removed before adding matchup-specific saves.
    saves_base=p.save_points_per_app.fillna(0.)
    p["save_xp"] = (1-p.save_weight)*saves_base+p.save_weight*p.save_points_per_xga*p.xga
    p["other_xp"] = p.other_per_app-saves_base
    # Revised goalkeeper-only model. The historical minutes share is an
    # exposure correction for short appearances, not a predicted lineup.
    def flag(k): return p.get("override_"+k,pd.Series(False,index=p.index)).fillna(False)
    p["keeper_expected_saves"]=np.nan
    p["keeper_bonus_xp"]=np.nan
    p["keeper_save_source"]=""
    if "keeper_model" in p:
        revise=p.pos.eq("GK") & p.keeper_model.eq("matchup") & p.appearances.gt(0)
        minutes=p.keeper_minutes_share
        con=revise & ~flag("concession_rate") & minutes.notna()
        p.loc[con,"conceded_xp"]=expected_concession_points(p.loc[con,"xga"]*minutes[con])
        split=revise & p.save_split_available & ~flag("save_points_per_xga")
        mu=p.get("keeper_team_saves",pd.Series(np.nan,index=p.index))*minutes
        modeled=split & np.isfinite(mu) & mu.ge(0)
        p.loc[split,"save_xp"]=saves_base[split]
        p.loc[split,"keeper_save_source"]="Historical save points (fallback)"
        p.loc[modeled,"keeper_expected_saves"]=mu[modeled]
        p.loc[modeled,"save_xp"]=(1-p.save_weight[modeled])*saves_base[modeled]+p.save_weight[modeled]*expected_save_points(mu[modeled])
        p.loc[modeled,"keeper_save_source"]="Opponent-adjusted save volume"
        p.loc[revise & flag("save_points_per_xga"),"keeper_save_source"]="Manual xGA save rate"
        p.loc[revise & ~p.save_split_available & ~flag("save_points_per_xga"),"keeper_save_source"]="Combined historical Other"
        bonus=revise & p.save_split_available & ~flag("other_per_app") & p[["keeper_bonus_cs","keeper_bonus_no_cs","keeper_other_residual"]].notna().all(axis=1)
        prob=p.clean_sheet*p.p60
        p.loc[bonus,"keeper_bonus_xp"]=(prob*p.keeper_bonus_cs+(1-prob)*p.keeper_bonus_no_cs)[bonus]
        p.loc[bonus,"other_xp"]=p.loc[bonus,"keeper_bonus_xp"]+p.loc[bonus,"keeper_other_residual"]
    # Keep exactly one copy of every scoring component. The previous mode
    # retains its historical Other for like-for-like retrospective comparison.
    for c in EVENT_COMPONENTS: p[c]=0.
    p["attack_return_probability"]=np.nan
    p["earned_cs_probability"]=np.nan
    events=p.get("scoring_model",pd.Series("residual",index=p.index)).eq("events")
    if events.any():
        p.loc[events,"other_xp"]=0.
        # Poisson approximation for one or more FPL goals/assists conditional
        # on appearing. CS probability is specifically earning FPL CS points.
        ar=-np.expm1(-p.attack_xp.clip(lower=0)/p.points_per_return)
        cs=(p.p60*p.clean_sheet).where(p.pos.ne("FWD"),0.).clip(0,1)
        p.loc[events,"attack_return_probability"]=ar[events]
        p.loc[events,"earned_cs_probability"]=cs[events]
        bonus=((1-ar)*(1-cs)*p.bonus_00 + ar*(1-cs)*p.bonus_10
               +(1-ar)*cs*p.bonus_01+ar*cs*p.bonus_11)
        p.loc[events,"bonus_xp"]=bonus[events]
        for key,points in EVENT_POINTS.items():
            p.loc[events,EVENT_COLUMNS[key]]=points*p.loc[events,"event_"+key]
        # No residual fallback for incomplete GK history. Preserve manual
        # saves overrides, and use known save points if a matchup fit is absent.
        g=events & p.pos.eq("GK") & p.appearances.gt(0) & ~flag("save_points_per_xga")
        fallback=p.event_save_baseline
        mu=p.get("keeper_team_saves",pd.Series(np.nan,index=p.index))*p.keeper_minutes_share
        matchup=g & p.keeper_model.eq("matchup")
        modeled=matchup & np.isfinite(mu) & mu.ge(0)
        missing=g & ~p.save_split_available
        p.loc[matchup|missing,"save_xp"]=fallback[matchup|missing]
        p.loc[matchup|missing,"keeper_save_source"]="Observed save points (position-shrunk fallback)"
        p.loc[modeled,"keeper_expected_saves"]=mu[modeled]
        p.loc[modeled,"save_xp"]=(1-p.save_weight[modeled])*fallback[modeled]+p.save_weight[modeled]*expected_save_points(mu[modeled])
        p.loc[modeled,"keeper_save_source"]="Opponent-adjusted save volume"
        p.loc[events & p.pos.eq("GK"),"keeper_bonus_xp"]=p.loc[events & p.pos.eq("GK"),"bonus_xp"]
    p["xp"] = p[COMPONENTS].sum(axis=1,min_count=len(COMPONENTS))
    p["conditional_xp"]=p.xp
    p["manual_excluded"]=[int(gw) in gws if pd.notna(gw) else False for gw,gws in zip(p.gameweek,p.excluded_gameweeks)]
    # Explicit user exclusions are the only zero/non-appearance forecast.
    p.loc[p.manual_excluded,["xp",*COMPONENTS]]=0.
    p.loc[p.manual_excluded,"keeper_bonus_xp"]=0.
    # Don't imply a projection for an unknown player unless every applicable
    # parameter has been explicitly supplied.
    return p


def summarize_player_fixtures(p, gameweeks):
    """Aggregate multiple fixtures per week; blank cells remain blank."""
    if p.empty:
        return pd.DataFrame()
    cols = ["player_id","player","name","pos","team_code","price","status","availability","unavailable",
            "news","chance_next","appearances","historical_ppg","recent_apps","recent_fixtures","last_app_gw",
            "last_app_date","low_sample","previous_apps","previous_prior_used","save_split_available",
            "save_points_per_app","overridden","excluded_gameweeks","scoring_model",*PARAMS]
    cols=[c for c in cols if c in p]
    info = p[cols].drop_duplicates("player_id").set_index("player_id")
    totals = p.groupby("player_id")[["xp","conditional_xp",*COMPONENTS]].sum(min_count=1)
    totals["excluded_fixtures"]=p.groupby("player_id").manual_excluded.sum()
    weekly = p.groupby(["player_id","gameweek"]).xp.sum(min_count=1).unstack("gameweek")
    weekly = weekly.reindex(columns=list(gameweeks)); weekly.columns = [f"GW{g}" for g in gameweeks]
    return info.join(totals).join(weekly).reset_index()


def _show_parameter_editor(st, rates, effective, season, overrides):
    """One player editor; blank means no override. Export keeps edits portable."""
    with st.expander("Player rate overrides"):
        st.caption("Automatic rates are recalculated from completed appearances. Leave an override blank to use the calculated rate. Overrides never predict whether a player will play.")
        ordered = rates.sort_values(["player","player_id"])
        labels = {int(row.player_id): f"{row.player} · {row.pos} ({int(row.appearances)} apps)" for row in ordered.itertuples()}
        if not labels: return
        pid = st.selectbox("Edit player",list(labels),format_func=labels.get,key=f"edit_player_{season}")
        auto = ordered.loc[ordered.player_id.eq(pid)].iloc[0]
        current = effective.loc[effective.player_id.eq(pid)].iloc[0]
        key = (str(season),int(pid))
        existing = overrides.get(key,{})
        rev = st.session_state.get("xp_edit_revision",0)
        new = {}
        with st.form(f"xp_rates_{season}_{pid}_{rev}"):
            for k,(label,lo,hi) in PARAMS.items():
                if k=="other_per_app" and auto.scoring_model=="events": continue
                if k=="defcon_rate" and auto.pos=="GK": continue
                if k=="concession_rate" and auto.pos not in ("GK","DEF"): continue
                if k=="save_points_per_xga" and auto.pos!="GK": continue
                av = auto[k]
                auto_label = ("not available" if pd.isna(av) else f"{av:.1%}" if k in ("p60","defcon_rate") else f"{av:.3f}")
                # Percent inputs are displayed as intuitive percentages.
                factor = 100 if k in ("p60","defcon_rate") else 1
                val = existing.get(k)
                new[k] = st.number_input(
                    f"{label} (auto: {auto_label})",
                    min_value=lo*factor,max_value=hi*factor,
                    value=None if val is None else float(val*factor),
                    step=1.0 if factor==100 else .01,format="%.1f" if factor==100 else "%.3f",
                    placeholder="Blank = automatic",key=f"xp_rate_{season}_{pid}_{rev}_{k}")
                if new[k] is not None: new[k] /= factor
            excluded=st.multiselect("Manually exclude gameweeks", list(range(1,39)),
                default=list(existing.get("excluded_gameweeks",())), key=f"xp_exclude_{season}_{pid}_{rev}",
                help="All fixtures in these gameweeks receive zero points. Use only for known absences; this does not estimate minutes.")
            c1,c2=st.columns(2)
            save=c1.form_submit_button("Apply overrides")
            reset=c2.form_submit_button("Reset to automatic")
        if save or reset:
            vals={k:float(v) for k,v in new.items() if v is not None} if save else {}
            if save and auto.scoring_model=="events" and "other_per_app" in existing: vals["other_per_app"]=existing["other_per_app"]
            if save and excluded: vals["excluded_gameweeks"]=tuple(sorted(excluded))
            if vals: overrides[key]=vals
            else: overrides.pop(key,None)
            st.session_state["xp_overrides"]=overrides
            st.session_state["xp_edit_revision"]=rev+1
            st.rerun()
        if existing: st.caption("Overrides saved for this player. Other overrides apply only to the previous scoring model.")
        st.divider()
        st.caption("Overrides are session-only unless saved. Export the CSV and commit it to data/player_overrides.csv in GitHub, or re-upload it in another session.")
        st.download_button("Export overrides CSV",override_frame(overrides).to_csv(index=False).encode(),
                           file_name="player_overrides.csv",mime="text/csv",key="xp_export")
        uploaded=st.file_uploader("Import overrides CSV",type="csv",key="xp_import")
        if uploaded is not None and st.button("Use uploaded overrides",key="xp_import_apply"):
            try:
                st.session_state["xp_overrides"]=parse_overrides(pd.read_csv(io.BytesIO(uploaded.getvalue()),dtype={"season":str}))
                st.session_state["xp_edit_revision"]=rev+1
                st.rerun()
            except Exception as exc:
                st.error(f"Invalid overrides CSV: {exc}")


def player_settings_editor(st):
    defaults=load_player_settings()
    if "player_settings" not in st.session_state:
        st.session_state.player_settings=defaults.dict()
    # Migrate a session saved before the new GK setting was introduced.
    current=PlayerSettings(**st.session_state.player_settings).dict()
    with st.expander("Player model settings"):
        with st.form(f"player_settings_form_{st.session_state.get('player_settings_rev',0)}"):
            weight=st.slider("Expected player production weight",0.,1.,float(current["xg_weight"]),.05,format="%.2f",key=f"pmodel_weight_{st.session_state.get('player_settings_rev',0)}")
            prev=st.slider("Previous-season share of attacking prior",0.,1.,float(current["previous_weight"]),.05,format="%.2f",key=f"pmodel_prev_{st.session_state.get('player_settings_rev',0)}")
            prior=st.number_input("Player prior matches",min_value=0.,max_value=30.,value=float(current["prior_matches"]),step=1.,key=f"pmodel_prior_{st.session_state.get('player_settings_rev',0)}")
            keeper=st.selectbox("Goalkeeper model",list(KEEPER_MODELS),
                                index=list(KEEPER_MODELS).index(current["keeper_model"]),
                                format_func=KEEPER_MODELS.get,key=f"pmodel_keeper_{st.session_state.get('player_settings_rev',0)}")
            scoring=st.selectbox("FPL scoring model",list(SCORING_MODELS),
                                index=list(SCORING_MODELS).index(current["scoring_model"]),
                                format_func=SCORING_MODELS.get,key=f"pmodel_scoring_{st.session_state.get('player_settings_rev',0)}")
            saves=st.slider("Goalkeeper matchup save weight",0.,1.,float(current["save_weight"]),.05,format="%.2f",key=f"pmodel_saves_{st.session_state.get('player_settings_rev',0)}")
            st.caption("Save weight blends the chosen matchup model with historical save points. Missing matchup data uses historical saves; manual GK rate overrides retain their original formulas.")
            apply=st.form_submit_button("Apply player settings")
            reset=st.form_submit_button("Reset player defaults")
        if apply or reset:
            settings=defaults if reset else PlayerSettings(weight,prev,prior,saves,keeper,scoring)
            st.session_state.player_settings=settings.dict()
            st.session_state.player_settings_rev=st.session_state.get("player_settings_rev",0)+1
            # Form widget values are rebuilt from current settings on rerun.
            st.rerun()
        st.download_button("Export player model settings",json.dumps(current,indent=2)+"\n",
                           file_name="player_model_settings.json",mime="application/json")
    return PlayerSettings(**current)

def render_player_projections(d, season, ratings, baseline, previous=None):
    import streamlit as st
    st.title("Player projections")
    st.caption("Expected FPL points conditional on making an appearance in each fixture. No predicted minutes, lineup selection or non-appearance probabilities.")
    if d["players"].empty or d["player_matches"].empty:
        st.info("Player projections need the current-season player snapshot and completed player histories. Select the live dataset and run the existing refresh workflow.")
        return
    fx=d["fixtures"]
    now=pd.Timestamp.now(tz="UTC")
    kickoff=pd.to_datetime(fx.kickoff_time,utc=True,errors="coerce")
    upcoming=fx.loc[~fx.finished & fx.gameweek.notna() & (kickoff.gt(now)|kickoff.isna())].copy()
    if upcoming.empty:
        st.info("No remaining scheduled fixtures in this dataset.")
        return
    if "xp_overrides" not in st.session_state:
        path=Path(DATA)/"player_overrides.csv"
        try: st.session_state["xp_overrides"]=parse_overrides(pd.read_csv(path,dtype={"season":str})) if path.exists() else {}
        except Exception as exc:
            st.error(f"Committed overrides invalid: {exc}");st.session_state["xp_overrides"]={}
    overrides=st.session_state["xp_overrides"]
    settings=player_settings_editor(st)
    old=previous_player_totals(previous)
    if settings.previous_weight>0 and old.empty:
        st.info(f"No usable {preceding_season(season)} player-code archive. The prior falls back to position averages. Re-import that season with the updated history importer to enable player priors.")
    rates=build_player_rates(d["players"],d["player_matches"],d["matches"],settings=settings,previous_totals=old)
    if rates.attrs.get("actual_fallback_rows"):
        st.caption(f"{rates.attrs['actual_fallback_rows']} historical appearance rows have incomplete xG/xA; actual production used for both parts of the blend.")
    if rates.empty:
        st.info("No supported players in this dataset.");return
    effective=effective_rates(rates,overrides,season)
    if rates.attrs.get("skipped_rows"):
        st.warning(f"{rates.attrs['skipped_rows']} incomplete historical appearance rows excluded; inspect the data refresh if unexpected.")
    possible=sorted(upcoming.gameweek.astype(int).unique())
    a,b,c=st.columns([1,1,2])
    start=a.selectbox("Start gameweek",possible,key="xp_start")
    max_horizon=min(15,39-start)
    horizon=b.slider("Gameweeks",1,max_horizon,min(6,max_horizon),key="xp_horizon") if max_horizon>1 else 1
    if max_horizon==1: b.metric("Gameweeks",1)
    pos=c.multiselect("Position",["GK","DEF","MID","FWD"],default=["GK","DEF","MID","FWD"],key="xp_pos")
    gws=list(range(start,min(39,start+horizon)))
    p=project_player_fixtures(effective,project(upcoming[upcoming.gameweek.isin(gws)],ratings,baseline,season))
    if p.empty:
        st.info("No player fixtures in this window.");return
    if settings.scoring_model=="events":
        st.caption("Explicit FPL scoring: bonus is conditional on attacking returns and earned clean sheets; no historical miscellaneous residual.")
        coverage=rates.attrs.get("event_coverage",{})
        incomplete=[k for k,n in coverage.items() if n<rates.attrs.get("event_rows",0)]
        if incomplete:
            st.warning("Incomplete historical event fields: "+", ".join(incomplete)+". Only observed rows inform these rates; wholly missing events use zero or an observed positional prior.")
        audited=rates.attrs.get("audit_rows",0)
        if audited and rates.attrs.get("audit_mismatches",0):
            st.caption(f"Scoring audit: {rates.attrs['audit_mismatches']} of {audited} complete historical appearances did not reconcile to explicit recorded scoring. No residual is projected.")
    if settings.keeper_model=="matchup" and rates.attrs.get("keeper_save_model") is None:
        st.info("Insufficient complete historical keeper save data for matchup fitting; historical save points are used until enough data is available.")
    summary=summarize_player_fixtures(p,gws)
    f1,f2=st.columns([1,2])
    club=f1.selectbox("Club",["All"]+sorted(summary.team_code.unique()),key="xp_club")
    search=f2.text_input("Find player",key="xp_query")
    min_app=st.number_input("Minimum historical appearances",min_value=0,max_value=38,value=1,step=1,key="xp_min_app")
    hide=st.checkbox("Hide currently unavailable players",value=True,key="xp_hide_unavailable",
                    help="Injured, suspended, unavailable, not available or FPL 0% next-round chance. This is a ranking filter, not a future availability forecast.")
    v=summary[summary.pos.isin(pos)&summary.appearances.ge(min_app)].copy()
    if hide: v=v[~v.unavailable]
    v["Recent apps"]=v.recent_apps.astype(str)+"/"+v.recent_fixtures.astype(str)
    v["Sample"]=np.where(v.low_sample,"Small (<5 apps)","")
    v["last_app_date"]=pd.to_datetime(v.last_app_date,utc=True,errors="coerce").dt.strftime("%Y-%m-%d")
    v["excluded_gameweeks"]=v.excluded_gameweeks.map(lambda g:";".join(map(str,g)))
    if club!="All": v=v[v.team_code.eq(club)]
    if search: v=v[v.player.str.contains(search,case=False,regex=False,na=False)|v.name.str.contains(search,case=False,regex=False,na=False)]
    st.caption("Gameweek totals sum scheduled fixtures, including doubles; — means no fixture or insufficient data. Players must appear for these projections to apply. Small samples and player role changes can distort rates.")
    details=st.checkbox("Show scoring-component totals",value=False,key="xp_components")
    show_rates=st.checkbox("Show effective player rates",value=False,key="xp_rates_visible")
    columns=["player","pos","team_code","xp"]+[f"GW{g}" for g in gws]+[
        "availability","Recent apps","appearances","Sample","last_app_gw","previous_apps","price","overridden"]
    columns+=["chance_next","news"]
    if v.excluded_fixtures.gt(0).any(): columns+=["conditional_xp","excluded_gameweeks"]
    st.caption("Recent apps counts appearances in the current club’s latest five completed fixtures. Official availability is a current snapshot, not an assumption about future fixtures. Manual GW exclusions are applied to totals; conditional xP is preserved.")
    components=scoring_components(settings.scoring_model)
    if details: columns+=components
    if show_rates: columns+=[k for k in PARAMS if k!="other_per_app" or settings.scoring_model=="residual"]
    names={"player":"Player","pos":"Pos","team_code":"Club","appearances":"Apps","price":"£m","overridden":"Edited",**LABELS,
           "goal_points_per_team_goal":"G+A pts / goal","p60":"60+ rate","defcon_rate":"Defcon rate",
           "concession_rate":"Deduction / GA","save_points_per_xga":"Save pts / xGA","other_per_app":"Other incl. baseline saves / app",
           "availability":"Status","last_app_gw":"Last played GW","previous_apps":"Prior-season apps",
           "news":"FPL news","chance_next":"Next-round FPL chance (%)","conditional_xp":"Conditional xP","excluded_gameweeks":"Excluded GWs"}
    tab=v.sort_values("xp",ascending=False,na_position="last")[columns].rename(columns=names)
    fm={c:"{:.2f}" for c in ["Total xP","£m",*[f"GW{g}" for g in gws],*[LABELS[k] for k in COMPONENTS]] if c in tab}
    if show_rates: fm.update({"G+A pts / goal":"{:.3f}","60+ rate":"{:.1%}","Defcon rate":"{:.1%}",
                               "Deduction / GA":"{:.3f}","Save pts / xGA":"{:.3f}","Other incl. baseline saves / app":"{:.2f}"})
    if "Conditional xP" in tab: fm["Conditional xP"]="{:.2f}"
    st.dataframe(tab.style.format(fm,na_rep="—"),hide_index=True,width="stretch",height=min(650,40+35*max(1,len(tab))))
    st.download_button("Download player projections CSV",v.sort_values("xp",ascending=False).to_csv(index=False).encode(),file_name=f"gw{start}_player_projections.csv",mime="text/csv",key="xp_download")
    _show_parameter_editor(st,rates,effective,season,overrides)
    st.subheader("Player fixture breakdown")
    if not v.empty:
        ordered=v.sort_values("xp",ascending=False,na_position="last")
        options={int(x.player_id):f"{x.player} ({x.team_code})" for x in ordered.itertuples()}
        pid=st.selectbox("Player",list(options),format_func=options.get,key="xp_detail")
        q=p[p.player_id.eq(pid)].sort_values(["gameweek","kickoff_time"]).copy()
        selected=ordered.loc[ordered.player_id.eq(pid)].iloc[0]
        st.caption(f"{selected.availability} · Recent appearances {selected['Recent apps']} · Last played GW {selected.last_app_gw if pd.notna(selected.last_app_gw) else '—'} · Previous-season appearances {selected.previous_apps}")
        if selected.news: st.info(selected.news)
        q["Opponent"]=q.opponent_code+" ("+q.venue+")"
        detail_cols=["gameweek","Opponent","xg","xga","clean_sheet","conditional_xp","manual_excluded","xp",*components]
        if settings.scoring_model=="events":
            detail_cols+=["attack_return_probability","earned_cs_probability"]
        if selected.pos=="GK" and settings.keeper_model=="matchup":
            detail_cols+=["keeper_expected_saves","keeper_save_source"]
            if settings.scoring_model=="residual": detail_cols+=["keeper_bonus_xp"]
        view=q[detail_cols].rename(columns={"gameweek":"GW","xg":"Team xG","xga":"Team xGA","clean_sheet":"Team CS","conditional_xp":"Conditional xP","manual_excluded":"Excluded",
                                            "keeper_expected_saves":"Expected saves","keeper_bonus_xp":"Bonus (in Other)","keeper_save_source":"Save model",
                                            "attack_return_probability":"P(G or A)","earned_cs_probability":"P(earned CS)",**LABELS})
        fmt={k:"{:.2f}" for k in ["Team xG","Team xGA","Total xP","Conditional xP",*[LABELS[x] for x in COMPONENTS]]}
        fmt["Team CS"]="{:.1%}"
        fmt.update({k:"{:.1%}" for k in ["P(G or A)","P(earned CS)"] if k in view})
        fmt.update({k:"{:.2f}" for k in ["Expected saves","Bonus (in Other)"] if k in view})
        st.dataframe(view.style.format(fmt,na_rep="—"),hide_index=True,width="stretch")
        if settings.scoring_model=="events":
            with st.expander("Conditional bonus rates for this player"):
                labels={"00":"Neither attacking return nor earned CS","10":"Attacking return only",
                        "01":"Earned clean sheet only","11":"Both"}
                states=["00","10"] if selected.pos=="FWD" else ["00","10","01","11"]
                bonus_table=pd.DataFrame({"Historical return state":[labels[k] for k in states],
                    "Expected bonus if state occurs":[float(q.iloc[0]["bonus_"+k]) for k in states]})
                st.dataframe(bonus_table.style.format({"Expected bonus if state occurs":"{:.3f}"}),
                             hide_index=True,width="stretch")
                st.caption("Position-shrunk historical averages, including zero-bonus appearances, not guaranteed bonus awards.")
    with st.expander("How projections are calculated"):
        st.markdown("""
- **Appearance:** 1 + historical fraction of appearances lasting 60+ minutes.
- **Goals and assists:** blend actual and expected goal + assist FPL points, and blend actual and expected full-team goals in appearances, before taking their ratio. Expected assists are calibrated to FPL assists by position using the eligible historical sample. Multiply the rate by team expected goals.
- **Clean sheets:** position-specific clean sheet points × historical 60+ fraction × team Poisson clean sheet probability.
- **Defcon:** 2 × historical probability of reaching the position-specific threshold (10 for DEF, 12 for MID/FWD).
- **Concessions:** DEF retains the historical deduction rate times xGA. Revised GK uses the expected one-point deduction for every two goals under a Poisson goal count.
- **Saves:** revised GK fits separate opponent-adjusted team save counts, then computes expected points for every three saves under a Poisson count. Blend with historical save points using the configured weight. The legacy model uses save points per xGA.
- **Bonus (explicit model):** estimate average bonus for four historical states (attacking return or none, earned clean sheet or none), shrink each player toward their position using at least 10 pseudo-appearances, then weight these means by the projected probabilities. Goal/assist return probability uses a Poisson event-count approximation and player goals-to-assists mix; earned CS is the 60+ fraction times team clean sheet probability (zero for FWD). The two events are assumed independent. Bonus without either event is learned from actual matches, including rare bonus awards.
- **Cards, own goals and penalty misses (explicit model):** historical events per appearance, regularized by position, times the FPL deduction. Red cards replace same-match yellow deductions.
- **Penalty saves (explicit model):** five points times the observed league-wide GK penalty saves per 90, scaled by historical appearance exposure. Penalties faced are not recorded; a keeper saving one penalty in a small sample is not enough evidence to project a higher opportunity rate. Missing event data is not recovered through a residual.
- **Other (previous model only):** the original historical residual, including bonus. Its override is preserved but ignored in explicit scoring. No unexplained points are projected in explicit mode.

Zero-minute games are excluded from player rates. Goal/assist and concession rates shrink using full-90 equivalents; defcon, saves and event rates use appearance equivalents. The attacking prior combines positional averages and qualifying prior-season player history matched by permanent code and position. Current-season data alone decides 60+ and defcon rates. Status filtering is not a probabilistic availability model. Manual gameweek exclusions override only the selected fixtures. The team model is independent.
""")
