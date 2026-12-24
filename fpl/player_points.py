"""Appearance-conditional FPL points, using existing team projections.

No predicted minutes, projected lineup or squad selection. All player rates use
completed appearances, including cameos but excluding zero-minute fixtures.
"""
from pathlib import Path
import io
import numpy as np
import pandas as pd

from fpl.data import DATA
from fpl.model import project

POSITION = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD", "1": "GK", "2": "DEF",
            "3": "MID", "4": "FWD", "GK": "GK", "GKP": "GK", "DEF": "DEF",
            "MID": "MID", "FWD": "FWD"}
GOAL_POINTS = {"GK": 10, "DEF": 6, "MID": 5, "FWD": 4}
CS_POINTS = {"GK": 4, "DEF": 4, "MID": 1, "FWD": 0}
DEFCON_THRESHOLD = {"DEF": 10, "MID": 12, "FWD": 12}
# Bounds are validation limits for manual inputs, not fitted parameters.
PARAMS = {
    "goal_points_per_team_goal": ("Goal + assist points per team goal", 0., 20.),
    "p60": ("60+ minutes per appearance", 0., 1.),
    "defcon_rate": ("Defcon qualification rate", 0., 1.),
    "concession_rate": ("Points deducted per team goal conceded", 0., 1.),
    "other_per_app": ("Other points per appearance", -20., 30.),
}
OVERRIDE_COLS = ["season", "player_id", *PARAMS]
COMPONENTS = ["appearance_xp", "attack_xp", "cs_xp", "defcon_xp", "conceded_xp", "other_xp"]
LABELS = {"appearance_xp":"Appearance", "attack_xp":"Goals + assists", "cs_xp":"Clean sheets",
          "defcon_xp":"Defcon", "conceded_xp":"Concessions", "other_xp":"Other", "xp":"Total xP"}


def build_player_rates(players, player_matches, matches, prior=5.):
    """Current-season roster and appearance-based empirical rates.

    Goal/assist and concession exposure priors mirror the backtests (five
    positional full-90 equivalents). Defcon and other points use five
    positional appearance equivalents. P60 is the actual appearance fraction.
    """
    if players.empty:
        return pd.DataFrame()
    if prior < 0:
        raise ValueError("Prior must be non-negative.")
    base = players.copy().drop_duplicates("player_id")
    base["pos"] = base.position.map(POSITION)
    base = base[base.pos.notna()].copy()
    for c in ("name", "web_name", "price", "status"):
        if c not in base:
            base[c] = np.nan
    base["player"] = base.web_name.fillna(base.name).fillna(base.player_id.astype(str))
    base = base[["player_id", "team_id", "player", "name", "pos", "price", "status"]]
    need = ["minutes","goals_scored","assists","clean_sheets","goals_conceded","total_points"]
    missing = set(need + ["fixture_id", "player_id", "team_id"]) - set(player_matches)
    if missing:
        raise ValueError(f"Player history missing fields: {sorted(missing)}")
    f = matches[["fixture_id","home_team_id","away_team_id","home_goals","away_goals"]]
    if f.fixture_id.duplicated().any() or player_matches.duplicated(["fixture_id","player_id"]).any():
        raise ValueError("Duplicate fixture/player rows. Refresh validated data first.")
    h = player_matches.merge(f, on="fixture_id", how="inner", validate="many_to_one")
    h = h.merge(base[["player_id","pos"]], on="player_id", how="inner", validate="many_to_one")
    for key in need:
        h[key] = pd.to_numeric(h[key], errors="coerce")
    for key in ("defensive_contribution","clearances_blocks_interceptions","tackles","recoveries"):
        h[key] = pd.to_numeric(h.get(key, pd.Series(np.nan,index=h.index)), errors="coerce")
    h = h[h.minutes.gt(0)].copy()
    # Derive count only if official aggregate is not available.
    derived = h.clearances_blocks_interceptions + h.tackles + np.where(h.pos.eq("DEF"), 0, h.recoveries)
    h["dc"] = h.defensive_contribution.fillna(pd.Series(derived,index=h.index))
    h.loc[h.pos.eq("GK"), "dc"] = 0.
    n_before = len(h)
    # A row with incomplete scoring cannot safely be split into components.
    h = h.dropna(subset=[*need,"dc","home_goals","away_goals"])
    h = h[h.team_id.eq(h.home_team_id) | h.team_id.eq(h.away_team_id)].copy()
    skipped = n_before - len(h)
    h["gf"] = np.where(h.team_id.eq(h.home_team_id),h.home_goals,h.away_goals)
    h["ga"] = np.where(h.team_id.eq(h.home_team_id),h.away_goals,h.home_goals)
    h["n"] = 1.
    h["m"] = h.minutes.clip(0,90)/90
    h["sixty"] = h.minutes.ge(60).astype(float)
    h["att"] = h.goals_scored*h.pos.map(GOAL_POINTS)+3*h.assists
    h["cs"] = h.clean_sheets*h.pos.map(CS_POINTS)
    h["hit"] = (h.dc >= h.pos.map(DEFCON_THRESHOLD).fillna(np.inf)).astype(float)
    h["pen"] = np.where(h.pos.isin(["GK","DEF"]),np.floor(h.goals_conceded/2),0)
    h["other"] = h.total_points - (1+h.sixty) - h.att - h.cs - 2*h.hit + h.pen
    fields = ["n","m","sixty","gf","ga","att","hit","pen","other","total_points"]
    totals = h.groupby("player_id")[fields].sum()
    pos_totals = h.groupby("pos")[fields].sum()
    z = base.merge(totals, left_on="player_id",right_index=True,how="left")
    for k in fields:
        z["pos_"+k] = z.pos.map(pos_totals[k])
    def ratio(num, den, exposure):
        a = z[num] + prior*z["pos_"+num]/z["pos_"+exposure]
        b = z[den] + prior*z["pos_"+den]/z["pos_"+exposure]
        return a.div(b.where(b.gt(0)))
    z["goal_points_per_team_goal"] = ratio("att","gf","m")
    z["p60"] = z.sixty/z.n
    z["defcon_rate"] = ratio("hit","n","n")
    z["concession_rate"] = ratio("pen","ga","m")
    z["other_per_app"] = ratio("other","n","n")
    z.loc[z.pos.eq("GK"),"defcon_rate"] = 0.
    z.loc[~z.pos.isin(["GK","DEF"]),"concession_rate"] = 0.
    z["appearances"] = z.n.fillna(0).astype(int)
    z["historical_ppg"] = z.total_points/z.n
    z.loc[z.appearances.eq(0),list(PARAMS)] = np.nan
    result = z[[*base.columns,"appearances","historical_ppg",*PARAMS]].copy()
    result.attrs["skipped_rows"] = skipped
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
        if vals: result[(season,int(pid))] = vals
    return result


def override_frame(overrides):
    return pd.DataFrame([{"season":s,"player_id":p,**v} for (s,p),v in sorted(overrides.items())],columns=OVERRIDE_COLS)


def effective_rates(rates, overrides, season):
    r = rates.copy()
    if r.empty:
        return r
    r["overridden"] = False
    for idx, player in r.iterrows():
        vals = overrides.get((str(season),int(player.player_id)),{})
        for k,v in vals.items():
            if k in PARAMS:
                r.at[idx,k] = v
                r.at[idx,"overridden"] = True
    # These components never apply in these positions.
    r.loc[r.pos.eq("GK"),"defcon_rate"] = 0.
    r.loc[~r.pos.isin(["GK","DEF"]),"concession_rate"] = 0.
    return r


def project_player_fixtures(rates, team_forecasts):
    """One conditional projection per player and fixture. Missing data stays NA."""
    if rates.empty or team_forecasts.empty:
        return pd.DataFrame()
    columns = ["fixture_id","gameweek","kickoff_time","team_id","team_code","opponent_code","venue","xg","xga","clean_sheet"]
    p = rates.merge(team_forecasts[columns],on="team_id",how="inner",validate="many_to_many")
    if p.empty:
        return p
    p["appearance_xp"] = 1+p.p60
    p["attack_xp"] = p.goal_points_per_team_goal*p.xg
    p["cs_xp"] = p.pos.map(CS_POINTS)*p.p60*p.clean_sheet
    p["defcon_xp"] = 2*p.defcon_rate
    p["conceded_xp"] = -p.concession_rate*p.xga
    p["other_xp"] = p.other_per_app
    p["xp"] = p[COMPONENTS].sum(axis=1,min_count=len(COMPONENTS))
    # Don't imply a projection for an unknown player unless every applicable
    # parameter has been explicitly supplied.
    return p


def summarize_player_fixtures(p, gameweeks):
    """Aggregate multiple fixtures per week; blank cells remain blank."""
    if p.empty:
        return pd.DataFrame()
    cols = ["player_id","player","name","pos","team_code","price","status","appearances","historical_ppg","overridden",*PARAMS]
    info = p[cols].drop_duplicates("player_id").set_index("player_id")
    totals = p.groupby("player_id")[["xp",*COMPONENTS]].sum(min_count=1)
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
                if k=="defcon_rate" and auto.pos=="GK": continue
                if k=="concession_rate" and auto.pos not in ("GK","DEF"): continue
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
            c1,c2=st.columns(2)
            save=c1.form_submit_button("Apply overrides")
            reset=c2.form_submit_button("Reset to automatic")
        if save or reset:
            vals={k:float(v) for k,v in new.items() if v is not None} if save else {}
            if vals: overrides[key]=vals
            else: overrides.pop(key,None)
            st.session_state["xp_overrides"]=overrides
            st.session_state["xp_edit_revision"]=rev+1
            st.rerun()
        if existing: st.caption("Overrides active for this player.")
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


def render_player_projections(d, season, ratings, baseline):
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
    rates=build_player_rates(d["players"],d["player_matches"],d["matches"])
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
    summary=summarize_player_fixtures(p,gws)
    f1,f2=st.columns([1,2])
    club=f1.selectbox("Club",["All"]+sorted(summary.team_code.unique()),key="xp_club")
    search=f2.text_input("Find player",key="xp_query")
    min_app=st.number_input("Minimum historical appearances",min_value=0,max_value=38,value=1,step=1,key="xp_min_app")
    v=summary[summary.pos.isin(pos)&summary.appearances.ge(min_app)].copy()
    if club!="All": v=v[v.team_code.eq(club)]
    if search: v=v[v.player.str.contains(search,case=False,regex=False,na=False)|v.name.str.contains(search,case=False,regex=False,na=False)]
    st.caption("Gameweek totals sum scheduled fixtures, including doubles; — means no fixture or insufficient data. Players must appear for these projections to apply. Small samples and player role changes can distort rates.")
    details=st.checkbox("Show scoring-component totals",value=False,key="xp_components")
    show_rates=st.checkbox("Show effective player rates",value=False,key="xp_rates_visible")
    columns=["player","pos","team_code","xp"]+[f"GW{g}" for g in gws]+["appearances","price","overridden"]
    if details: columns+=COMPONENTS
    if show_rates: columns+=list(PARAMS)
    names={"player":"Player","pos":"Pos","team_code":"Club","appearances":"Apps","price":"£m","overridden":"Edited",**LABELS,
           "goal_points_per_team_goal":"G+A pts / goal","p60":"60+ rate","defcon_rate":"Defcon rate",
           "concession_rate":"Deduction / GA","other_per_app":"Other / app"}
    tab=v.sort_values("xp",ascending=False,na_position="last")[columns].rename(columns=names)
    fm={c:"{:.2f}" for c in ["Total xP","£m",*[f"GW{g}" for g in gws],*[LABELS[k] for k in COMPONENTS]] if c in tab}
    if show_rates: fm.update({"G+A pts / goal":"{:.3f}","60+ rate":"{:.1%}","Defcon rate":"{:.1%}",
                               "Deduction / GA":"{:.3f}","Other / app":"{:.2f}"})
    st.dataframe(tab.style.format(fm,na_rep="—"),hide_index=True,width="stretch",height=min(650,40+35*max(1,len(tab))))
    st.download_button("Download player projections CSV",v.sort_values("xp",ascending=False).to_csv(index=False).encode(),file_name=f"gw{start}_player_projections.csv",mime="text/csv",key="xp_download")
    _show_parameter_editor(st,rates,effective,season,overrides)
    st.subheader("Player fixture breakdown")
    if not v.empty:
        ordered=v.sort_values("xp",ascending=False,na_position="last")
        options={int(x.player_id):f"{x.player} ({x.team_code})" for x in ordered.itertuples()}
        pid=st.selectbox("Player",list(options),format_func=options.get,key="xp_detail")
        q=p[p.player_id.eq(pid)].sort_values(["gameweek","kickoff_time"]).copy()
        q["Opponent"]=q.opponent_code+" ("+q.venue+")"
        view=q[["gameweek","Opponent","xg","xga","clean_sheet","xp",*COMPONENTS]].rename(columns={"gameweek":"GW","xg":"Team xG","xga":"Team xGA","clean_sheet":"Team CS",**LABELS})
        fmt={k:"{:.2f}" for k in ["Team xG","Team xGA","Total xP",*[LABELS[x] for x in COMPONENTS]]}
        fmt["Team CS"]="{:.1%}"
        st.dataframe(view.style.format(fmt,na_rep="—"),hide_index=True,width="stretch")
    with st.expander("How projections are calculated"):
        st.markdown("""
- **Appearance:** 1 + historical fraction of appearances lasting 60+ minutes.
- **Goals and assists:** historical FPL goal + assist points per full team goal in games the player appeared, multiplied by team expected goals.
- **Clean sheets:** position-specific clean sheet points × historical 60+ fraction × team Poisson clean sheet probability.
- **Defcon:** 2 × historical probability of reaching the position-specific threshold (10 for DEF, 12 for MID/FWD).
- **Concessions:** negative historical points deducted per opponent goal in appearances, multiplied by expected goals against (GK/DEF only).
- **Other:** historical residual points per appearance, including bonus, cards, keeper saves and other events not modeled separately.

Zero-minute games are excluded from player rates. Goal/assist and concession rates shrink toward position averages using five full-90 equivalents; defcon and other rates use five appearance equivalents. This is a current-season conditional model, not a forecast of availability. Changes in player rates apply to every selected fixture. No team-model settings or data refresh behavior are changed.
""")
