"""Walk-forward evaluation of appearance-conditional player models.

No availability forecast, current injury status, or manual overrides enter
historical scoring. Each batch uses the team's actual historical fixture/club,
the forecast team rates, and player statistics available before the deadline.
"""
from dataclasses import replace
import math
import numpy as np
import pandas as pd
from fpl.model import rolling_backtest, eligible_history
from fpl.player_points import (
    PlayerSettings, COMPONENTS, _base, scoring_history, calibrated_history, previous_player_totals,
    rate_table, score_player_forecasts, player_settings_editor,
    fit_keeper_save_model, keeper_save_forecasts,
)

def comparison_variants(current):
    legacy=PlayerSettings(0.,0.,5.,0.,"legacy","residual")
    return {
        "Original · actual production":legacy,
        "25% expected":replace(legacy,xg_weight=.25),
        "50% expected":replace(legacy,xg_weight=.50),
        "75% expected":replace(legacy,xg_weight=.75),
        "100% expected":replace(legacy,xg_weight=1.),
        "75% + player prior":PlayerSettings(.75,.50,5.,0.,"legacy","residual"),
        "Legacy · xGA saves":PlayerSettings(keeper_model="legacy",scoring_model="residual"),
        "Revised · GK save volume + bonus":PlayerSettings(scoring_model="residual"),
        "Previous scoring · matched settings":replace(current,scoring_model="residual"),
        "Explicit FPL scoring · matched settings":replace(current,scoring_model="events"),
        "Custom settings":current,
    }

def rolling_player_backtest(data, season, team_settings, variants, previous=None, last_n=None,
                            min_matches=50, min_apps=1):
    if data["players"].empty or data["player_matches"].empty:
        return pd.DataFrame()
    base=_base(data["players"])
    # Raw rows retain actual scoring and identities; calibrate xA anew at every cutoff.
    h=scoring_history(data["players"],data["player_matches"],data["matches"])
    previous_totals=previous_player_totals(previous)
    team_forecasts=rolling_backtest(data["matches"],data["teams"],team_settings,season,min_matches=min_matches,last_n=last_n)
    if team_forecasts.empty: return pd.DataFrame()
    pieces=[]
    cache={}
    for (gw,cutoff),pred in team_forecasts.groupby(["gameweek","forecast_cutoff"],sort=False):
        test_fixtures=set(pred.fixture_id)
        train_matches=eligible_history(data["matches"],pd.Timestamp(cutoff))
        train_matches=train_matches.loc[~train_matches.fixture_id.isin(test_fixtures)]
        train_fixtures=set(train_matches.fixture_id)
        training=calibrated_history(h[h.fixture_id.isin(train_fixtures)])
        # Known only after kickoff: solely the evaluation cohort. No minutes
        # or actual match outcomes are used to estimate player rates.
        actual=h[h.fixture_id.isin(test_fixtures)][["player_id","fixture_id","team_id","pos","att","hit","cs","savepts","save_valid","total_points","bonus","actual_unexplained"]]
        if training.empty or actual.empty: continue
        forecasts=pred[["fixture_id","team_id","team_code","opponent_code","venue","xg","xga","clean_sheet","gameweek","forecast_cutoff"]].copy()
        model=fit_keeper_save_model(training,train_matches) if any(s.keeper_model=="matchup" for s in variants.values()) else None
        forecasts["keeper_team_saves"]=keeper_save_forecasts(pred,model)
        observed=actual.merge(forecasts,on=["fixture_id","team_id"],validate="many_to_one")
        cache.clear()
        for label,settings in variants.items():
            if settings in cache:
                result=cache[settings].copy()
            else:
                rates=rate_table(base,training,settings,previous_totals)
                rates=rates[rates.appearances.ge(min_apps)]
                # Historical club is taken from the actual fixture, not a
                # season-end club snapshot. Position is fixed by season.
                match=observed.merge(rates.drop(columns=["team_id","pos"]),on="player_id",validate="many_to_one")
                if match.empty: continue
                scored=score_player_forecasts(match)
                scored=scored.dropna(subset=["xp","attack_xp","total_points"])
                result=scored[["gameweek","forecast_cutoff","fixture_id","player_id","player","team_code","pos",
                    "appearances","previous_prior_used","xp",*COMPONENTS,
                    "total_points","att","hit","cs","savepts","save_valid","keeper_save_source","bonus","actual_unexplained","scoring_model"]].copy()
                result=result.rename(columns={"total_points":"actual_xp","att":"actual_attack","cs":"actual_cs","savepts":"actual_saves","bonus":"actual_bonus"})
                result["actual_defcon"]=2*result.hit
                result=result.drop(columns="hit")
                cache[settings]=result.copy()
            result["model"]=label
            result["season"]=season
            pieces.append(result)
    if not pieces: return pd.DataFrame()
    p=pd.concat(pieces,ignore_index=True)
    # Identical evaluation cohort across variants: no model gets credit for
    # silently dropping harder cases.
    keys=["season","fixture_id","player_id"]
    counts=p.groupby(keys).model.nunique()
    common=counts[counts.eq(len(variants))].reset_index()[keys]
    return p.merge(common,on=keys,how="inner",validate="many_to_one")

def split_player_batches(p):
    """Last chronological quarter within each evaluated season; no random split."""
    keys=p[["season","gameweek","forecast_cutoff"]].drop_duplicates().sort_values("forecast_cutoff")
    late=[]
    for _,b in keys.groupby("season",sort=False):
        if len(b)>=4: late.append(b.tail(max(1,math.ceil(len(b)*.25))))
    if not late: return p,p.iloc[:0].copy()
    sel=pd.concat(late)[["season","gameweek"]].assign(_late=True)
    tagged=p.merge(sel,on=["season","gameweek"],how="left",validate="many_to_one")
    return tagged[tagged._late.isna()].drop(columns="_late"),tagged[tagged._late.eq(True)].drop(columns="_late")

def evaluate_players(p):
    if p.empty: return {"n":0}
    err=p.xp-p.actual_xp
    atk=p.attack_xp-p.actual_attack
    attackers=p.pos.isin(["MID","FWD"])
    keepers=p.pos.eq("GK")
    def rms(e): return float(np.sqrt(np.mean(e**2))) if len(e) else np.nan
    bonus_mask=p.scoring_model.eq("events") & p.actual_bonus.notna()
    audit=p.actual_unexplained.dropna()
    return dict(n=len(p),rmse=rms(err),mae=float(err.abs().mean()),bias=float(err.mean()),
                attack_n=int(attackers.sum()),attack_rmse=rms(atk[attackers]),
                gk_n=int(keepers.sum()),gk_rmse=rms(err[keepers]),
                gk_save_rmse=rms((p.save_xp-p.actual_saves)[keepers&p.save_valid]),
                prior_n=int(p.previous_prior_used.sum()),
                bonus_n=int(bonus_mask.sum()),bonus_rmse=rms((p.bonus_xp-p.actual_bonus)[bonus_mask]),
                bonus_bias=float((p.bonus_xp-p.actual_bonus)[bonus_mask].mean()),
                audit_n=len(audit),audit_mismatch=int(audit.abs().gt(1e-7).sum()))

def metrics_table(p):
    if p.empty:return pd.DataFrame()
    return pd.DataFrame([{"Model":label,**evaluate_players(q)} for label,q in p.groupby("model",sort=False)])

def render_player_lab(season, available, team_settings, get_data, get_previous):
    import streamlit as st
    st.title("Player model lab")
    st.caption("Evaluate points conditional on playing; no predicted lineup, minutes or present-day availability. The latest quarter of evaluated gameweeks in each season is held out.")
    if not available:
        st.info("Import a historical season or refresh live data before running this lab.")
        return
    settings=player_settings_editor(st)
    choices=[s for s in available if s!="DEMO"]
    names=st.multiselect("Player validation seasons",choices,default=[season] if season in choices else choices[-1:])
    n=st.slider("Last completed gameweeks per season",4,38,38,key="player_lab_n")
    min_apps=st.number_input("Minimum prior appearances",1,20,1,key="player_lab_apps")
    pos=st.multiselect("Evaluate positions",["GK","DEF","MID","FWD"],default=["GK","DEF","MID","FWD"],key="player_lab_pos")
    variants=comparison_variants(settings)
    selected=st.multiselect("Models to compare",list(variants),default=["Previous scoring · matched settings","Explicit FPL scoring · matched settings"],key="player_lab_variants_v3")
    if not names or not selected or not pos: st.info("Select seasons, positions and models.");return
    variants={key:variants[key] for key in selected}
    signature=(tuple(names),n,min_apps,tuple(variants.items()),team_settings)
    if st.button("Run player backtest",key="run_player_lab"):
        pieces=[];notes=[]
        with st.spinner("Evaluating historical player appearances…"):
            for name in names:
                data,_=get_data(name)
                if data["players"].empty:
                    notes.append(f"{name}: missing player identity metadata. Re-import the season with the updated archive importer.")
                    continue
                prev=get_previous(name,data)
                if prev is None or previous_player_totals(prev).empty:
                    notes.append(f"{name}: no usable prior-season archive; models use positional priors.")
                p=rolling_player_backtest(data,name,team_settings,variants,previous=prev,last_n=n,min_apps=int(min_apps))
                if not p.empty: pieces.append(p)
                else: notes.append(f"{name}: no eligible forecasts. At least 50 previous matches and the selected player history are needed.")
        st.session_state.player_lab_result=(signature,pd.concat(pieces,ignore_index=True) if pieces else pd.DataFrame(),notes)
    saved=st.session_state.get("player_lab_result")
    if not saved or saved[0]!=signature:
        st.caption("Run the backtest to compare the original model and alternative player parameters on identical actual appearances.")
        return
    for note in saved[2]: st.info(note)
    p=saved[1]
    if p.empty: return
    p=p[p.pos.isin(pos)]
    if p.empty: st.info("No appearances match the selected positions.");return
    earlier,late=split_player_batches(p)
    fmt={k:"{:.3f}" for k in ["rmse","mae","bias","attack_rmse","gk_rmse","gk_save_rmse","bonus_rmse","bonus_bias"]}
    for label,q in [("All evaluated gameweeks",p),("Earlier evaluation",earlier),("Held-out latest gameweeks",late)]:
        st.subheader(label)
        if q.empty: st.info("Not enough completed batches for a held-out comparison.")
        else: st.dataframe(metrics_table(q).style.format(fmt,na_rep="—"),hide_index=True,width="stretch")
    st.caption("Compare the two matched-settings models to isolate the scoring changes. Bonus RMSE/bias is reported only for explicit scoring; old bonus is embedded in Other. Audit mismatches count complete observed rows whose recorded point components do not reconcile; they are never forecast as residual points.")
    st.caption("RMSE and MAE are points per appearance (lower is better); bias is forecast minus actual. Attack RMSE uses MID/FWD goals + assists only; GK RMSE uses total keeper points; GK save RMSE uses known save points. Prior n counts appearances using a previous-season player prior.")
    by=[]
    for (label,position),q in p.groupby(["model","pos"],sort=False):
        by.append({"Model":label,"Position":position,**evaluate_players(q)})
    with st.expander("Performance by position"):
        st.dataframe(pd.DataFrame(by).style.format(fmt,na_rep="—"),hide_index=True,width="stretch")
    st.download_button("Download walk-forward player forecasts CSV",p.to_csv(index=False).encode(),
                       file_name="player_backtest.csv",mime="text/csv")
    st.caption("Histories are restricted to matches eligible before each forecast batch. Historical positions are season classifications; historical clubs come from actual fixture rows. Latest results should not be repeatedly optimized.")
