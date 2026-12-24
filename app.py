"""Streamlit front end. No live API calls; the independent workflow owns data."""
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from fpl.data import DATA,demo_data,load_season,seasons,load_odds
from fpl.player_points import render_player_projections, preceding_season
from fpl.player_lab import render_player_lab
from fpl.model import (Settings,load_settings,fit_strengths,project,rolling_backtest,eligible_history,
                       attach_odds,evaluate,split_batches,tuning_candidates)

st.set_page_config(page_title="FPL Projection Lab",page_icon="⚽",layout="wide",
                   initial_sidebar_state="expanded")
st.markdown("""<style>
.block-container {padding-top:2rem; padding-bottom:3rem;max-width:1600px}
[data-testid="stMetric"] {border:1px solid #DCE6E0;border-radius:12px;padding:12px 16px;background:#FFFFFF}
[data-testid="stMetricLabel"] {font-weight:600}
</style>""",unsafe_allow_html=True)

@st.cache_data(ttl=900,show_spinner=False)
def cached_load(season,version):
    return demo_data() if season=="DEMO" else load_season(season)

def get_data(season):
    version="demo" if season=="DEMO" else (DATA/"seasons"/season/"metadata.json").stat().st_mtime_ns
    return cached_load(season,version)

def get_previous_data(season, current):
    """Previous completed season only, never data after the current season started."""
    name=preceding_season(season)
    if name not in seasons(): return None
    previous,_=get_data(name)
    if previous["players"].empty or len(previous["matches"])!=380 or not previous["fixtures"].finished.all():
        return None
    end=pd.to_datetime(previous["matches"].kickoff_time,utc=True).max()
    start=pd.to_datetime(current["fixtures"].kickoff_time,utc=True).min()
    if pd.isna(end) or pd.isna(start) or end>=start: return None
    return previous

@st.cache_data(max_entries=40,show_spinner=False)
def ratings_cached(matches,teams,settings):
    return fit_strengths(matches,teams,settings)

@st.cache_data(max_entries=150,show_spinner=False)
def predictions_cached(matches,teams,settings,season,last_n):
    return rolling_backtest(matches,teams,settings,season,last_n=last_n)

def backtest_set(names,last_n,settings):
    pieces=[]
    for name in names:
        d,_=get_data(name)
        p=predictions_cached(d["matches"],d["teams"],settings,name,last_n)
        if not p.empty: pieces.append(p)
    return pd.concat(pieces,ignore_index=True) if pieces else pd.DataFrame()

def download_csv(df,name,key):
    st.download_button("Download CSV",df.to_csv(index=False).encode(),file_name=name,
                       mime="text/csv",key=key)

def show_df(df,fmt=None,**kwargs):
    if fmt:
        st.dataframe(df.style.format(fmt,na_rep="—"),width="stretch",hide_index=True,**kwargs)
    else: st.dataframe(df,width="stretch",hide_index=True,**kwargs)

def title(text,sub):
    st.title(text)
    st.caption(sub)

def fmt_num(x,d=2):
    return "—" if pd.isna(x) else f"{x:.{d}f}"

def model_name(s):
    return ("Opponent-adjusted" if s.opponent_adjusted else "Workbook") + (" · recency" if s.half_life else " · equal weights")

def settings_from_sidebar():
    defaults=load_settings()
    if "pending" in st.session_state:
        p=st.session_state.pop("pending")
        st.session_state.update(xg=p.xg_weight,home=p.home_advantage,
                                decay=p.half_life is not None,half=p.half_life or 15.,
                                adjust=p.opponent_adjusted,ridge=p.prior_matches)
    st.sidebar.subheader("Model settings")
    x=st.sidebar.slider("Weight on xG / xGA",0.,1.,float(defaults.xg_weight),.001,format="%.3f",key="xg")
    home=st.sidebar.slider("Home scoring adjustment (goals)",0.,.5,float(defaults.home_advantage),.001,format="%.3f",key="home")
    decay=st.sidebar.checkbox("Recency weighting",value=defaults.half_life is not None,key="decay")
    half=st.sidebar.slider("Half-life (matches)",2.,40.,float(defaults.half_life or 15.),1.,disabled=not decay,key="half")
    adjust=st.sidebar.checkbox("Opponent-adjust team strengths",value=defaults.opponent_adjusted,key="adjust")
    ridge=st.sidebar.slider("Strength regularization (prior matches)",0.,12.,float(defaults.prior_matches),1.,disabled=not adjust,key="ridge")
    st.sidebar.caption("The shipped defaults use opponent-adjusted strengths with equal historical weights. Change settings independently from the player model.")
    if st.sidebar.button("Reset to committed defaults"):
        st.session_state.pending=defaults;st.rerun()
    settings=Settings(x,home,half if decay else None,adjust,ridge)
    st.sidebar.download_button("Export model settings",json.dumps(settings.dict(),indent=2)+"\n",file_name="model_settings.json",mime="application/json")
    return settings

def odds_source():
    try: base=load_odds()
    except Exception as exc:
        st.sidebar.error(f"Odds file invalid: {exc}")
        base=pd.DataFrame(columns=["season","gameweek","team_code","fixture_id","probability"])
    if "custom_odds" in st.session_state: return st.session_state.custom_odds
    return base

def color(v,low,high,reverse=False):
    if not np.isfinite(v): return "background-color:#E9EDEA;color:#60746A"
    t=float(np.clip((v-low)/(high-low),0,1))
    if reverse:t=1-t
    # Soft red through neutral to green, legible dark text.
    a,b,c=np.array([247,204,196]),np.array([248,248,243]),np.array([160,220,188])
    rgb=np.rint(a+(b-a)*t*2 if t<.5 else b+(c-b)*(t-.5)*2).astype(int)
    return f"background-color:rgb({rgb[0]},{rgb[1]},{rgb[2]});color:#173127"

def metric_info(metric):
    return {
        "Expected goals":("xg",.6,2.6,False,"sum"),
        "Expected goals conceded":("xga",.6,2.6,True,"sum"),
        "Clean sheet odds":("clean_sheet",.10,.55,False,"sum"),
        "Opponent defense difficulty":("opponent_concession",.6,1.4,False,"mean"),
        "Opponent attack difficulty":("opponent_attack",.6,1.4,True,"mean"),
        "Attack matchup vs league average":("attack_delta",-.8,.8,False,"sum"),
        "Defense matchup vs league average":("defense_delta",-.8,.8,False,"sum")
    }[metric]

def matrix_view(p,teams,gws,metric):
    field,lo,hi,reverse,agg=metric_info(metric)
    p=p.copy()
    p["attack_delta"]=p.xg-p.goal_baseline
    p["defense_delta"]=p.goal_baseline-p.xga
    team_order=teams.team_code.tolist()
    grid=pd.DataFrame("—",index=team_order,columns=[f"GW{g}" for g in gws])
    vals=pd.DataFrame(np.nan,index=grid.index,columns=grid.columns)
    for (team,gw),grp in p.groupby(["team_code","gameweek"]):
        if team not in grid.index or gw not in gws:continue
        cells=[]
        for r in grp.sort_values("kickoff_time").itertuples():
            x=getattr(r,field)
            display=f"{x:.0%}" if field=="clean_sheet" else f"{x:+.2f}" if field.endswith("_delta") else f"{x:.2f}"
            cells.append(f"{r.opponent_code} ({r.venue}) {display}")
        grid.loc[team,f"GW{int(gw)}"]=" / ".join(cells)
        vals.loc[team,f"GW{int(gw)}"]=grp[field].sum() if agg=="sum" else grp[field].mean()
    summary=vals.sum(axis=1,min_count=1) if agg=="sum" else p.groupby("team_code")[field].mean().reindex(team_order)
    order=summary.sort_values(ascending=reverse,na_position="last").index
    grid=grid.loc[order]; vals=vals.loc[order]
    total_name="Expected CS" if field=="clean_sheet" else ("Total" if agg=="sum" else "Mean")
    grid.insert(0,total_name,summary.loc[order].map(lambda x:fmt_num(x)))
    shades=pd.DataFrame("",index=grid.index,columns=grid.columns)
    for col in vals:
        shades.loc[:,col]=vals[col].map(lambda v:color(v,lo,hi,reverse))
    shades.loc[:,total_name]="font-weight:700;background-color:#EDF4EF;color:#173127"
    grid.index.name="Team"
    st.dataframe(grid.style.apply(lambda _:shades,axis=None),width="stretch",
                 height=min(790,39+35*len(grid)),column_config={total_name:st.column_config.TextColumn(total_name,width="small")})
    st.caption("Green = favorable; red = unfavorable. Double gameweeks show each fixture separately. "
               "Totals count all fixtures; expected clean sheets are summed probabilities (not the probability of at least one clean sheet).")
    return p

def show_fixture_detail(p,teams):
    if p.empty:return
    st.subheader("Inspect a matchup")
    c1,c2=st.columns(2)
    team=c1.selectbox("Team",sorted(p.team_code.unique()),key="detail_team")
    available=sorted(p.loc[p.team_code.eq(team),"gameweek"].dropna().astype(int).unique())
    gw=c2.selectbox("Gameweek",available,key="detail_gw")
    sub=p.loc[p.team_code.eq(team)&p.gameweek.eq(gw)]
    for r in sub.itertuples():
        st.markdown(f"**{r.team_code} vs {r.opponent_code} ({r.venue})**")
        cols=st.columns(4); cols[0].metric("Expected goals",f"{r.xg:.2f}")
        cols[1].metric("Expected GA",f"{r.xga:.2f}");cols[2].metric("Clean sheet",f"{r.clean_sheet:.1%}")
        cols[3].metric("Opponent concession",f"{r.opponent_concession:.2f}×")
        venue=r.goal_baseline + (r.home_advantage if r.venue=="H" else -r.home_advantage)
        st.caption(f"Scoring calculation: {venue:.3f} venue baseline × {r.attack:.3f} attack × "
                   f"{r.opponent_concession:.3f} opponent concession = {r.xg:.3f}. "
                   f"Clean sheet = exp(−{r.xga:.3f}).")
        lam=np.arange(0,7)
        p1=[math.exp(-r.xg)*r.xg**k/math.factorial(k) for k in lam]
        p2=[math.exp(-r.xga)*r.xga**k/math.factorial(k) for k in lam]
        plot=pd.DataFrame({"Goals":[str(k) for k in lam]+["7+"],
                           "Team":[*p1,max(0,1-sum(p1))],"Opponent":[*p2,max(0,1-sum(p2))]}).melt("Goals",var_name="Side",value_name="Probability")
        fig=px.bar(plot,x="Goals",y="Probability",color="Side",barmode="group",
                   color_discrete_sequence=["#137B60","#AC7263"])
        fig.update_layout(height=260,margin=dict(l=8,r=8,t=5,b=5),legend_title_text="")
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig,width="stretch")

def fixture_explorer(d,season,s,r,b):
    title("Fixture explorer","Compare team attacking and defensive opportunities across your planning horizon.")
    fx=d["fixtures"]
    upcoming=fx.loc[~fx.finished & fx.gameweek.notna()]
    past=fx.loc[fx.finished & fx.gameweek.notna()]
    options=["Upcoming fixtures","Historical rolling forecasts"] if not upcoming.empty else ["Historical rolling forecasts"]
    scope=st.radio("View",options,horizontal=True,label_visibility="collapsed")
    if scope=="Upcoming fixtures":
        p=project(upcoming,r,b,season)
    else:
        with st.spinner("Reconstructing pre-gameweek forecasts…"):
            p=predictions_cached(d["matches"],d["teams"],s,season,38)
    if p.empty:
        st.info("Not enough validated match history for historical forecasts.")
        return
    possible=sorted(p.gameweek.dropna().astype(int).unique())
    c1,c2,c3=st.columns([1,1,2])
    start=c1.selectbox("Start gameweek",possible)
    max_horizon=min(15,39-start)
    horizon=c2.slider("Gameweeks",1,max_horizon,min(6,max_horizon)) if max_horizon>1 else 1
    if max_horizon==1:c2.metric("Gameweeks",1)
    metric=c3.selectbox("Metric",["Expected goals","Expected goals conceded","Clean sheet odds",
        "Opponent defense difficulty","Opponent attack difficulty","Attack matchup vs league average",
        "Defense matchup vs league average"])
    gws=list(range(start,min(start+horizon,39)))
    sub=p.loc[p.gameweek.isin(gws)]
    if sub.empty:
        st.info("No fixtures in the selected window.");return
    st.caption("Matchup deltas are model-based relative to the neutral actual-goals baseline; opponent ratings are normalized strengths.")
    matrix_view(sub,d["teams"],gws,metric)
    show_fixture_detail(sub,d["teams"])
    download_csv(sub,"fixture_projections.csv","fixture_download")

def team_ratings(d,s,r,b):
    title("Team ratings","See which teams are strong after accounting for the methodology you've selected.")
    c=st.columns(3);c[0].metric("League goals / team / match",f"{b['goal_baseline']:.3f}")
    c[1].metric("Blended strength baseline",f"{b['blend_baseline']:.3f}")
    c[2].metric("Validated matches",b["matches"])
    fig=px.scatter(r,x="attack",y="defense",text="team_code",hover_name="team_name",
          hover_data={"played":True,"raw_xg":":.2f","raw_xga":":.2f","attack":":.3f","defense":":.3f"},
          labels={"attack":"Attack strength (higher is better)","defense":"Defensive strength (higher is better)"})
    fig.update_traces(textposition="top center",marker=dict(size=10,color="#137B60"))
    fig.add_hline(y=1,line_dash="dot",line_color="#83978C")
    fig.add_vline(x=1,line_dash="dot",line_color="#83978C")
    fig.update_layout(height=405,margin=dict(l=10,r=10,t=12,b=10))
    st.plotly_chart(fig,width="stretch")
    st.caption("Concession strength >1 means a defense allows more than average. Defensive strength = reciprocal concession strength.")
    cols=["team_code","played","effective_matches","raw_goals_for","raw_goals_against","raw_xg","raw_xga","raw_attack","raw_concession","attack","concession"]
    labels={"team_code":"Team","played":"Matches","effective_matches":"Effective matches","raw_goals_for":"G / match","raw_goals_against":"GA / match","raw_xg":"xG / match","raw_xga":"xGA / match","raw_attack":"Unadjusted attack","raw_concession":"Unadjusted concession","attack":"Attack","concession":"Concession"}
    show_df(r[cols].rename(columns=labels).sort_values("Attack",ascending=False),
            {labels[k]:"{:.2f}" for k in cols[2:]})
    selected=st.selectbox("Team profile",r.team_code.tolist(),key="profile")
    team=r.loc[r.team_code.eq(selected)].iloc[0]
    hist=d["matches"]; trajectory=[]
    for gw,group in hist.dropna(subset=["gameweek"]).groupby("gameweek"):
        cutoff=pd.to_datetime(group.deadline_time,utc=True,errors="coerce").min()
        if pd.isna(cutoff):cutoff=pd.to_datetime(group.kickoff_time,utc=True).min()-pd.Timedelta(minutes=90)
        prev=eligible_history(hist,cutoff)
        if len(prev)<50:continue
        rr,_=ratings_cached(prev,d["teams"],s)
        item=rr.loc[rr.team_code.eq(selected)].iloc[0]
        trajectory.append({"Gameweek":int(gw),"Attack":item.attack,"Defense":item.defense})
    if trajectory:
        st.subheader(f"{team.team_name} · pre-gameweek rating history")
        plot=pd.DataFrame(trajectory).melt("Gameweek",var_name="Rating",value_name="Strength")
        f=px.line(plot,x="Gameweek",y="Strength",color="Rating",markers=True,color_discrete_sequence=["#137B60","#486F90"])
        f.add_hline(y=1,line_dash="dot",line_color="#83978C")
        f.update_layout(height=300,margin=dict(l=10,r=10,t=5,b=5),legend_title_text="")
        st.plotly_chart(f,width="stretch")
    st.subheader("Recent matches")
    rows=[]
    for m in hist.loc[(hist.home_team_id.eq(team.team_id))|(hist.away_team_id.eq(team.team_id))].sort_values("kickoff_time",ascending=False).head(12).itertuples():
        home=m.home_team_id==team.team_id
        opp=m.away_team_id if home else m.home_team_id
        opponent=r.loc[r.team_id.eq(opp),"team_code"].iloc[0]
        rows.append({"GW":int(m.gameweek),"Opponent":opponent,"Venue":"H" if home else "A",
                     "G":m.home_goals if home else m.away_goals,"GA":m.away_goals if home else m.home_goals,
                     "xG":m.home_xg if home else m.away_xg,"xGA":m.away_xg if home else m.home_xg})
    show_df(pd.DataFrame(rows),{"G":"{:.0f}","GA":"{:.0f}","xG":"{:.2f}","xGA":"{:.2f}"})

def gw_view(d,season,s,odds):
    title("Gameweek projections","Pre-deadline forecasts for historical rounds; latest available strengths for upcoming rounds.")
    fx=d["fixtures"]
    gws=sorted(fx.gameweek.dropna().astype(int).unique())
    next_=fx.loc[~fx.finished & fx.gameweek.notna(),"gameweek"]
    default=int(next_.min()) if len(next_) else max(gws)
    gw=st.selectbox("Gameweek",gws,index=gws.index(default))
    rows=fx.loc[fx.gameweek.eq(gw)]
    cutoff=pd.to_datetime(rows.deadline_time,utc=True,errors="coerce").min()
    if pd.isna(cutoff):cutoff=pd.to_datetime(rows.kickoff_time,utc=True,errors="coerce").min()-pd.Timedelta(minutes=90)
    now=pd.Timestamp.now(tz="UTC")
    is_past=rows.finished.any() or (pd.notna(cutoff) and cutoff<=now and season!="DEMO")
    if is_past:
        hist=eligible_history(d["matches"],cutoff)
        hist=hist.loc[~hist.fixture_id.isin(rows.fixture_id)]
        if len(hist)<50:
            st.warning("Not enough pre-deadline history to produce a reliable forecast.");return
    else:
        hist=d["matches"]
    r,b=ratings_cached(hist,d["teams"],s)
    p=attach_odds(project(rows,r,b,season),odds)
    p["cs_error"]=p.clean_sheet-p.market_cs
    cols=st.columns(3)
    top=p.sort_values("xg",ascending=False).iloc[0]
    cs=p.sort_values("clean_sheet",ascending=False).iloc[0]
    cols[0].metric("Top expected goals",f"{top.team_code} · {top.xg:.2f}")
    cols[1].metric("Top clean sheet",f"{cs.team_code} · {cs.clean_sheet:.1%}")
    cols[2].metric("Market comparisons",int(p.market_cs.notna().sum()))
    st.caption(f"Fitted from {len(hist)} matches. "+("Reconstructed pre-deadline projection—not an archived prediction." if is_past else "Current model projection."))
    p["opp"]=p.opponent_code+" ("+p.venue+")"
    choice=st.radio("Sort by",["Expected goals","Clean sheets","Fixture"],horizontal=True)
    p=p.sort_values({"Expected goals":"xg","Clean sheets":"clean_sheet","Fixture":"fixture_id"}[choice],ascending=choice=="Fixture")
    view=p[["team_code","opp","xg","xga","clean_sheet","market_cs","cs_error","actual_goals","actual_ga"]].rename(columns={
         "team_code":"Team","opp":"Opponent","xg":"xG","xga":"xGA","clean_sheet":"CS probability","market_cs":"Market CS","cs_error":"CS error","actual_goals":"Actual G","actual_ga":"Actual GA"})
    show_df(view,{"xG":"{:.2f}","xGA":"{:.2f}","CS probability":"{:.1%}","Market CS":"{:.1%}","CS error":"{:+.1%}","Actual G":"{:.0f}","Actual GA":"{:.0f}"})
    if p.market_cs.notna().any():
        e=p.cs_error.dropna()
        st.caption(f"Market MAE {100*e.abs().mean():.2f} pp · RMSE {100*np.sqrt(np.mean(e**2)):.2f} pp.")
    show_fixture_detail(p,d["teams"])
    download_csv(p,f"gw{gw}_projections.csv","gw_download")

def metrics_display(metrics):
    if metrics.get("n",0)==0:
        st.info("No eligible validation matches.");return
    c=st.columns(4)
    c[0].metric("Team-match forecasts",metrics["n"])
    c[1].metric("Goal deviance",f"{metrics['poisson_deviance']:.3f}")
    c[2].metric("Clean sheet Brier",f"{metrics['cs_brier']:.3f}")
    v=metrics["market_rmse"]
    c[3].metric("Market RMSE",f"{v*100:.2f} pp" if np.isfinite(v) else "—")
    st.caption(f"Goal MAE {metrics['goal_mae']:.3f} · CS log loss {metrics['cs_log_loss']:.3f} · Market rows {metrics['market_n']}. Lower is better for errors.")

def evaluation_charts(p):
    z=p.copy();z["actual_cs"]=z.actual_ga.eq(0).astype(int)
    z["bin"]=pd.cut(z.clean_sheet,bins=np.linspace(0,1,11),include_lowest=True)
    bins=z.groupby("bin",observed=True).agg(predicted=("clean_sheet","mean"),observed=("actual_cs","mean"),n=("actual_cs","size")).reset_index(drop=True)
    fig=px.scatter(bins,x="predicted",y="observed",size="n",hover_data=["n"],labels={"predicted":"Mean forecast CS probability","observed":"Observed clean sheet rate"})
    fig.add_trace(go.Scatter(x=[0,1],y=[0,1],mode="lines",line=dict(dash="dash",color="#879C91"),name="Perfect calibration"))
    fig.update_xaxes(range=[0,1],tickformat=".0%");fig.update_yaxes(range=[0,1],tickformat=".0%")
    fig.update_layout(height=335,margin=dict(l=10,r=10,t=5,b=5),showlegend=False)
    st.plotly_chart(fig,width="stretch")
    z["brier"]=(z.clean_sheet-z.actual_cs)**2;z["goal_abs_error"]=(z.xg-z.actual_goals).abs()
    by=z.groupby(["season","gameweek"],as_index=False).agg(brier=("brier","mean"),goal_mae=("goal_abs_error","mean"))
    st.dataframe(by.style.format({"brier":"{:.3f}","goal_mae":"{:.3f}"}),hide_index=True,width="stretch")

def model_lab(s,season,available,odds):
    title("Model lab","Compare model variants and tune only against earlier rolling forecasts. The latest quarter of gameweeks is held out.")
    choices=["DEMO"] if season=="DEMO" else available
    names=st.multiselect("Validation seasons",choices,default=[season])
    n=st.slider("Last completed gameweeks per season",4,38,12)
    if not names:st.info("Select a season.");return
    try:
        with st.spinner("Fitting historical gameweeks…"):
            p=backtest_set(names,n,s)
    except Exception as exc:
        st.error(f"Backtest failed: {exc}");return
    st.subheader(model_name(s))
    metrics_display(evaluate(p,odds))
    if p.empty:
        st.info("A minimum 50 completed training fixtures is required for each forecast.");return
    evaluation_charts(p)
    st.divider()
    st.subheader("Compare four model structures")
    st.caption("The same xG and venue parameters are applied to all variants; recency uses your selected half-life or 15 matches.")
    if st.button("Run model comparison",key="compare"):
        results=[]
        with st.spinner("Evaluating all four model variants…"):
            for adj,decay in [(False,False),(False,True),(True,False),(True,True)]:
                variant=replace(s,opponent_adjusted=adj,half_life=(s.half_life or 15.) if decay else None)
                q=backtest_set(names,n,variant)
                results.append({"Model":model_name(variant),**evaluate(q,odds)})
        st.session_state.comparison=(names,n,s,results)
    state=st.session_state.get("comparison")
    if state and state[:3]==(names,n,s):
        df=pd.DataFrame(state[3]);show_df(df,{"goal_mae":"{:.3f}","poisson_deviance":"{:.3f}","cs_brier":"{:.3f}","cs_log_loss":"{:.3f}","market_rmse":"{:.2%}"})
    st.divider()
    st.subheader("Tune model parameters")
    st.caption("27 configurations: xG weight, home adjustment and time decay; opponent adjustment and regularization stay fixed. "
               "The last 25% of evaluated gameweeks are not used for selecting the winner. "
               "Market odds are reported, not used as the optimization target.")
    target=st.selectbox("Optimization target",["poisson_deviance","cs_brier"],format_func=lambda x:{"poisson_deviance":"Goal Poisson deviance","cs_brier":"Clean sheet Brier score"}[x])
    if st.button("Run parameter search",key="tune"):
        try:
            split_batches(p)
            candidates=list(tuning_candidates(s));bar=st.progress(0,text="Evaluating candidate configurations")
            rows=[];all_results=[]
            for i,cand in enumerate(candidates,1):
                q=backtest_set(names,n,cand)
                early,late=split_batches(q)
                score=evaluate(early,odds)[target]
                all_results.append((score,cand,early,late))
                rows.append({**cand.dict(),"selection_error":score})
                bar.progress(i/len(candidates),text=f"Evaluated {i}/{len(candidates)}")
            winner=min(all_results,key=lambda v:v[0])
            _,best,early,late=winner
            base_early,base_late=split_batches(p)
            st.session_state.tune_result=dict(config=(names,n,s,target),table=pd.DataFrame(rows).sort_values("selection_error"),
                  best=best,early=evaluate(early,odds),late=evaluate(late,odds),
                  baseline_early=evaluate(base_early,odds),baseline_late=evaluate(base_late,odds))
            bar.empty()
        except Exception as exc:st.error(f"Tuning failed: {exc}")
    t=st.session_state.get("tune_result")
    if t and t["config"]==(names,n,s,target):
        best=t["best"]
        st.success(f"Selected xG weight {best.xg_weight:.1%}, venue {best.home_advantage:.3f}, half-life {best.half_life or 'off'}.")
        metrics=pd.DataFrame([{"Model":"Current · earlier",**t["baseline_early"]},{"Model":"Selected · earlier",**t["early"]},
                              {"Model":"Current · held-out",**t["baseline_late"]},{"Model":"Selected · held-out",**t["late"]}])
        show_df(metrics,{"goal_mae":"{:.3f}","poisson_deviance":"{:.3f}","cs_brier":"{:.3f}","cs_log_loss":"{:.3f}","market_rmse":"{:.2%}"})
        st.caption("Selection is not proof of superiority. Repeatedly optimizing against this held-out set will eventually overfit it.")
        with st.expander("All candidate selection scores"):show_df(t["table"],{"xg_weight":"{:.1%}","home_advantage":"{:.3f}","selection_error":"{:.4f}"})
        if st.button("Apply selected settings",key="apply_tuned"):
            st.session_state.pending=best;st.rerun()
    download_csv(attach_odds(p,odds),"rolling_backtest.csv","backtest_download")

def data_explorer(d,meta,odds):
    title("Data explorer","Inspect the validated inputs and archived player statistics.")
    cols=st.columns(3)
    cols[0].metric("Completed matches",len(d["matches"]))
    cols[1].metric("Player-match rows",len(d["player_matches"]))
    cols[2].metric("Scheduled fixtures",len(d["fixtures"]))
    st.write(f"**Source:** {meta.get('source')}  ·  **Updated:** {meta.get('updated_at')}")
    if meta.get("xg_method"):st.caption(meta["xg_method"])
    if meta.get("warnings"):
        with st.expander(f"Data quality warnings ({len(meta['warnings'])})"):
            for warning in meta["warnings"]:st.write(warning)
    tabs=st.tabs(["Matches","Players","Player history","Bookmaker odds","Archived forecasts"])
    with tabs[0]:
        table=d["matches"].copy()
        names=d["teams"].set_index("team_id").team_code
        table["Home"]=table.home_team_id.map(names);table["Away"]=table.away_team_id.map(names)
        show_df(table[["gameweek","fixture_id","kickoff_time","Home","Away","home_goals","away_goals","home_xg","away_xg"]].sort_values("kickoff_time",ascending=False),{"home_xg":"{:.2f}","away_xg":"{:.2f}"})
        download_csv(table,"matches.csv","match_rows")
    with tabs[1]:
        if d["players"].empty:st.info("No current player snapshot in this dataset.")
        else:
            table=d["players"].drop(columns=["raw_json"],errors="ignore")
            query=st.text_input("Search players",key="player_query")
            if query:table=table.loc[table.name.str.contains(query,case=False,regex=False,na=False)|table.web_name.str.contains(query,case=False,regex=False,na=False)]
            show_df(table);download_csv(table,"player_snapshot.csv","player_rows")
    with tabs[2]:
        table=d["player_matches"]
        if table.empty:st.info("Synthetic demo has no player histories.")
        else:
            team_filter=st.selectbox("Club",["All"]+d["teams"].team_code.tolist())
            if team_filter!="All":
                tid=d["teams"].loc[d["teams"].team_code.eq(team_filter),"team_id"].iloc[0]
                table=table.loc[table.team_id.eq(tid)]
            player_ids=sorted(table.player_id.unique())
            names=d["players"].set_index("player_id").web_name.to_dict() if not d["players"].empty else {}
            pid=st.selectbox("Player",["All"]+player_ids,format_func=lambda v:"All" if v=="All" else f"{names.get(v,'Player')} ({v})")
            if pid!="All":table=table.loc[table.player_id.eq(pid)]
            show_df(table.drop(columns=["raw_json"],errors="ignore").sort_values("gameweek",ascending=False))
            download_csv(table,"player_match_history.csv","player_history")
    with tabs[3]:
        st.caption("The 60 user-provided GW15–17 odds are seeded for 2026–27. Fixture ID is required if a club has multiple fixtures in a gameweek. Probabilities must be decimals (0.41 = 41%).")
        uploaded=st.file_uploader("Replace odds for this browser session",type="csv")
        if uploaded is not None:
            try:
                incoming=pd.read_csv(uploaded,dtype={"season":str,"team_code":str})
                required={"season","gameweek","team_code","fixture_id","probability"}
                if not required<=set(incoming):raise ValueError(f"Missing columns: {required-set(incoming)}")
                incoming["probability"]=pd.to_numeric(incoming.probability,errors="raise")
                if not incoming.probability.between(0,1,inclusive="neither").all():raise ValueError("Odds must be between 0 and 1.")
                incoming["gameweek"]=pd.to_numeric(incoming.gameweek,errors="raise").astype(int)
                incoming["fixture_id"]=pd.to_numeric(incoming.fixture_id,errors="raise")
                if not incoming.gameweek.between(1,38).all():raise ValueError("Invalid gameweek.")
                keys=["season","gameweek","team_code","fixture_id"]
                if incoming.duplicated(keys).any():raise ValueError("Duplicate bookmaker odds keys.")
                if st.button("Use uploaded odds"):
                    st.session_state.custom_odds=incoming;st.rerun()
            except Exception as exc:st.error(f"Invalid odds file: {exc}")
        if "custom_odds" in st.session_state and st.button("Restore repository odds"):
            del st.session_state.custom_odds;st.rerun()
        show_df(odds,{"probability":"{:.1%}"})
        download_csv(odds,"bookmaker_odds.csv","odds_download")
        st.caption("For permanent changes, commit the CSV to data/bookmaker_odds.csv in GitHub. Uploads are session-only.")
    with tabs[4]:
        directory=DATA/"snapshots"/meta["season"]
        files=sorted(directory.glob("GW*.parquet"))
        if not files:st.info("No pre-deadline snapshots collected yet.")
        else:
            file=st.selectbox("Snapshot",[x.name for x in files])
            snap=pd.read_parquet(directory/file)
            st.caption(f"Generated {snap.forecast_generated_at.iloc[0]} · deadline {snap.forecast_cutoff.iloc[0]} · committed model settings.")
            show_df(snap[["gameweek","team_code","opponent_code","venue","xg","xga","clean_sheet","training_matches"]],{"xg":"{:.2f}","xga":"{:.2f}","clean_sheet":"{:.1%}"})
            download_csv(snap,"archived_projection.csv","snapshot_download")

def main():
    available=seasons()
    st.sidebar.title("FPL Projection Lab")
    st.sidebar.caption("Fixture intelligence • team and player projections")
    opts=list(reversed(available))+["DEMO"]
    selected=st.sidebar.selectbox("Dataset",opts,format_func=lambda x:"Synthetic demo (not real data)" if x=="DEMO" else x)
    if not available:
        st.warning("No live dataset yet. Run the GitHub Actions refresh workflow, then reload. "
                   "The demo below is entirely synthetic and must not inform FPL decisions.")
    elif selected=="DEMO":
        st.warning("Synthetic demo — not player or match data. Do not use these projections for FPL.")
    try: d,meta=get_data(selected)
    except Exception as exc:
        st.error(f"Dataset could not be loaded: {exc}");st.stop()
    st.sidebar.caption(f"Source: {meta.get('source')}\n\nUpdated: {meta.get('updated_at')}")
    page=st.sidebar.radio("Navigate",["Fixture explorer","Player projections","Squad optimizer","Team ratings","Gameweek projections","Model lab","Player model lab","Data explorer"])
    s=settings_from_sidebar();odds=odds_source()
    if page=="Data explorer":
        data_explorer(d,meta,odds);return
    if page=="Player model lab":
        render_player_lab(selected,available,s,get_data,get_previous_data);return
    if len(d["matches"])<10:
        st.info("The dataset needs at least ten completed matches for team strengths. Visit Data explorer to inspect current inputs.")
        return
    try:
        r,b=ratings_cached(d["matches"],d["teams"],s)
        if page=="Fixture explorer":fixture_explorer(d,selected,s,r,b)
        elif page=="Player projections":render_player_projections(d,selected,r,b,get_previous_data(selected,d))
        elif page=="Squad optimizer":
            from fpl.squad_optimizer import render_squad_optimizer
            render_squad_optimizer(d,selected,r,b,get_previous_data(selected,d),s,meta.get("updated_at"))
        elif page=="Team ratings":team_ratings(d,s,r,b)
        elif page=="Gameweek projections":gw_view(d,selected,s,odds)
        else: model_lab(s,selected,available,odds)
    except Exception as exc:
        st.error(f"Unable to calculate this view: {exc}")
    st.sidebar.divider()
    st.sidebar.caption("Player projections are conditional on appearances; no minutes or availability forecast.")

if __name__=="__main__": main()
