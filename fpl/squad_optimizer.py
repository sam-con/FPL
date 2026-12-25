"""Fixed-budget FPL squad optimization over a window of future gameweeks.

The objective is appearance-conditional model xP from the weekly XI and captain.
Only squad membership needs integer variables. For any integer squad, choosing
the highest-scoring legal XI is an integral positional selection problem; its
highest-scoring member can also captain. The continuous weekly selections in
the MILP therefore attain exactly the same objective as a binary formulation.
We reconstruct legal, deterministic weekly lineups from the selected squad.
"""
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import math
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

POSITIONS = {"GK":2, "DEF":5, "MID":5, "FWD":3}
MIN_START = {"GK":1, "DEF":3, "MID":2, "FWD":1}
MAX_START = {"GK":1, "DEF":5, "MID":5, "FWD":3}
FORMATIONS = tuple((d,m,10-d-m) for d in range(3,6) for m in range(2,6)
                   if 1 <= 10-d-m <= 3)
KEEPER_STRATEGIES={"auto":"Optimize automatically",
                   "one":"One eligible starter + cheap reserve-only keeper",
                   "two":"Two eligible keepers (rotation allowed)"}


@dataclass
class SquadResult:
    squad: pd.DataFrame
    weekly: pd.DataFrame
    lineups: pd.DataFrame
    budget: float
    cost: float
    total_xp: float
    xi_xp: float
    captain_xp: float
    upper_bound: float
    gap: float
    seconds: float
    status: str
    candidate_count: int


def remaining_fixtures(fixtures, now=None):
    """Exclude already locked rounds, even if some matches have yet to start."""
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.to_datetime(now, utc=True)
    fx = fixtures.copy()
    kickoff = pd.to_datetime(fx.kickoff_time, utc=True, errors="coerce")
    deadline = pd.to_datetime(fx.get("deadline_time", pd.Series(pd.NaT,index=fx.index)), utc=True, errors="coerce")
    # Deadline is authoritative; when absent, approximate as first kickoff minus
    # 90 minutes for the whole gameweek, not the individual fixture's kickoff.
    inferred = kickoff.groupby(fx.gameweek).transform("min") - pd.Timedelta(minutes=90)
    cutoff = deadline.groupby(fx.gameweek).transform("min").fillna(inferred)
    return fx.loc[~fx.finished & fx.gameweek.notna() &
                  (cutoff.gt(now) | (cutoff.isna() & (kickoff.gt(now)|kickoff.isna())))].copy()


def prepare_pool(rates, forecasts, teams, gws, *, min_apps=3, min_recent=3,
                 hide_unavailable=True, exclude_doubtful=False, required_ids=()):
    """One row per player; sum doubles, zero real blanks, reject unknown xP.

    forecasts is the existing per-player/per-fixture projection table, so
    manual exclusions, user overrides, saves and defcon are already applied.
    Missing xP for any scheduled fixture excludes that player rather than
    allowing an unknown projection to masquerade as a zero-point blank.
    Cheap goalkeepers may be owned without passing starter eligibility or
    having projections. They are strictly reserve-only and never score.
    Explicitly required players bypass screens but still need valid projections
    to start.
    """
    gws=list(gws)
    pool=rates.copy()
    if pool.empty: return pool
    if pool.player_id.duplicated().any():
        raise ValueError("Duplicate player IDs in projected player rates.")
    pool=pool.merge(teams[["team_id","team_code"]],on="team_id",how="inner",validate="many_to_one")
    eligible=pool.appearances.ge(min_apps) & pool.recent_apps.ge(min_recent)
    if hide_unavailable: eligible &= ~pool.unavailable.astype(bool)
    if exclude_doubtful:
        eligible &= ~pool.status.eq("d") & ~pool.chance_next.lt(100)
    pool["starter_eligible"]=eligible | pool.player_id.isin(required_ids)
    pool=pool.loc[pool.pos.isin(POSITIONS) &
                  pd.to_numeric(pool.price,errors="coerce").gt(0) &
                  (pool.starter_eligible | pool.pos.eq("GK"))].copy()
    if forecasts.empty or pool.empty: return pool.iloc[0:0]
    f=forecasts.loc[forecasts.gameweek.isin(gws)].copy()
    if f.empty: return pool.iloc[0:0]
    if f.duplicated(["player_id","fixture_id"]).any():
        raise ValueError("Duplicate player/fixture projections.")
    f["xp"]=pd.to_numeric(f.xp,errors="coerce")
    # Each club's schedule is represented by one row per player per fixture.
    counts=f[["team_id","gameweek","fixture_id"]].drop_duplicates().groupby(["team_id","gameweek"]).size()
    per_player=f.groupby(["player_id","gameweek"]).agg(
        xp=("xp",lambda s:s.sum(min_count=len(s))),n=("fixture_id","size"))
    scheduled=pd.Series(0,index=pool.index,dtype=int)
    all_valid=pd.Series(True,index=pool.index)
    for gw in gws:
        count=counts.xs(gw,level="gameweek") if gw in counts.index.get_level_values("gameweek") else pd.Series(dtype=int)
        n=pool.team_id.map(count).fillna(0).astype(int)
        scheduled+=n
        at=per_player.xs(gw,level="gameweek") if gw in per_player.index.get_level_values("gameweek") else pd.DataFrame(columns=["xp","n"])
        score=pool.player_id.map(at.xp)
        observed=pool.player_id.map(at.n).fillna(0)
        all_valid &= (n.eq(0) | (observed.eq(n) & np.isfinite(score)))
        pool[f"GW{gw}"]=score.where(n.gt(0),0.)
    starter=pool.starter_eligible & all_valid & scheduled.gt(0)
    pool["reserve_only"]=pool.pos.eq("GK") & ~starter
    # Zero is an optimizer placeholder only, never a predicted appearance.
    pool.loc[pool.reserve_only,[f"GW{gw}" for gw in gws]]=0.
    return pool.loc[starter | pool.reserve_only].drop(columns="starter_eligible").reset_index(drop=True)


def _reserve_only(squad):
    return squad.get("reserve_only",pd.Series(False,index=squad.index)).fillna(False).astype(bool)

def _valid_squad(squad,budget_units,keeper_strategy="auto"):
    starters=int((squad.pos.eq("GK") & ~_reserve_only(squad)).sum())
    need={"auto":{1,2},"one":{1},"two":{2}}[keeper_strategy]
    return (len(squad)==15 and not squad.player_id.duplicated().any() and
            squad.pos.value_counts().to_dict()==POSITIONS and
            starters in need and not (_reserve_only(squad)&squad.pos.ne("GK")).any() and
            squad.groupby("team_code").size().max()<=3 and
            int(np.rint(squad.price.to_numpy(float)*10).sum())<=budget_units)


def _weekly_lineups(squad,gws):
    """Exact XI and captain for each week, by enumerating eight formations."""
    s=squad.reset_index(drop=True).copy()
    order={p:i for i,p in enumerate(POSITIONS)}
    weekly, lineups = [], []
    for gw in gws:
        field=f"GW{gw}"
        ranks={p:s.loc[s.pos.eq(p)].sort_values([field,"player_id"],ascending=[False,True])
               for p in POSITIONS}
        keeper=ranks["GK"].loc[~_reserve_only(ranks["GK"])].head(1)
        if keeper.empty: raise ValueError("At least one starting-eligible goalkeeper is required.")
        best=None
        for d,m,f in FORMATIONS:
            starters=pd.concat([keeper,ranks["DEF"].head(d),ranks["MID"].head(m),ranks["FWD"].head(f)])
            ranked=starters.sort_values([field,"player_id"],ascending=[False,True])
            xi=float(starters[field].sum()); bonus=float(ranked.iloc[0][field])
            score=xi+bonus
            if best is None or score>best[0]+1e-10:
                best=(score,xi,bonus,starters,ranked.iloc[0],ranked.iloc[1],f"{d}-{m}-{f}")
        score,xi,bonus,starters,captain,vice,formation=best
        assert len(starters)==11 and starters.pos.eq("GK").sum()==1
        starters=starters.copy()
        starters["_pos"]=starters.pos.map(order)
        starters=starters.sort_values(["_pos",field,"player_id"],ascending=[True,False,True])
        bench=s.loc[~s.player_id.isin(starters.player_id)]
        assert len(bench)==4
        outfield=bench.loc[~bench.pos.eq("GK")].sort_values([field,"player_id"],ascending=[False,True])
        reserve=bench.loc[bench.pos.eq("GK")]
        weekly.append(dict(gameweek=gw,formation=formation,captain=captain.player,
                           vice=vice.player,xi_xp=xi,captain_xp=bonus,total_xp=score))
        for group,role in [(starters,"XI"),(reserve,"Reserve GK"),(outfield,"Bench")]:
            for i,r in enumerate(group.itertuples(index=False),1):
                x=float(getattr(r,field)); start=role=="XI"
                cap=start and r.player_id==captain.player_id
                vc=start and r.player_id==vice.player_id
                backup=bool(getattr(r,"reserve_only",False))
                lineups.append(dict(gameweek=gw,player_id=r.player_id,player=r.player,pos=r.pos,
                                    team_code=r.team_code,price=r.price,
                                    role=("Reserve only" if backup else "Captain" if cap else "Vice" if vc else role if role!="Bench" else f"Bench {i}"),
                                    reserve_only=backup,
                                    starter=start,captain=cap,vice=vc,xp=x,
                                    counted_xp=x*(2 if cap else 1) if start else 0.))
    return pd.DataFrame(weekly),pd.DataFrame(lineups)


def _improve_unused_bench(pool,squad,lineups,gws,budget_units,time_limit,required_ids=(),keeper_strategy="auto"):
    """Maximize reserve depth while keeping every starter and required player.

    This is a small secondary MILP only when a slot was never used. It cannot
    lower the primary objective: all players in every original XI remain.
    It is not a probabilistic autosub model or a second global objective.
    """
    if time_limit<=.05: return squad
    used=set(lineups.loc[lineups.starter,"player_id"]) | set(required_ids)
    fixed=squad.loc[squad.player_id.isin(used)].copy()
    if len(fixed)==15: return squad
    candidates=pool.loc[~pool.player_id.isin(used)].copy()
    n=len(candidates)
    if not n: return squad
    needs={pos:cnt-int(fixed.pos.eq(pos).sum()) for pos,cnt in POSITIONS.items()}
    rows=[];lo=[];hi=[]
    for pos,num in needs.items():
        rows.append(candidates.pos.eq(pos).to_numpy(float));lo.append(num);hi.append(num)
    fixed_gk=int((fixed.pos.eq("GK") & ~_reserve_only(fixed)).sum())
    gl,gu={"auto":(1,2),"one":(1,1),"two":(2,2)}[keeper_strategy]
    rows.append((candidates.pos.eq("GK") & ~_reserve_only(candidates)).to_numpy(float))
    lo.append(gl-fixed_gk);hi.append(gu-fixed_gk)
    for club in candidates.team_code.unique():
        rows.append(candidates.team_code.eq(club).to_numpy(float));lo.append(0);hi.append(3-int(fixed.team_code.eq(club).sum()))
    rows.append(np.rint(candidates.price.to_numpy(float)*10));lo.append(0)
    hi.append(budget_units-int(np.rint(fixed.price*10).sum()))
    objective=candidates[[f"GW{w}" for w in gws]].sum(axis=1).to_numpy(float)
    sol=milp(-objective,integrality=np.ones(n,dtype=np.uint8),
             bounds=Bounds(np.zeros(n),np.ones(n)),
             constraints=LinearConstraint(np.vstack(rows),lo,hi),
             options={"time_limit":min(float(time_limit),1.),"mip_rel_gap":0.})
    if sol.x is None: return squad
    candidate=pd.concat([fixed,candidates.loc[np.asarray(sol.x)>.5]],ignore_index=True)
    if not _valid_squad(candidate,budget_units,keeper_strategy): return squad
    # If timed out, don't accept a shallower bench than the first solution.
    old=squad.loc[~squad.player_id.isin(used),[f"GW{w}" for w in gws]].to_numpy().sum()
    new=candidate.loc[~candidate.player_id.isin(used),[f"GW{w}" for w in gws]].to_numpy().sum()
    return candidate if new>=old-1e-9 else squad


def optimize_squad(pool,gws,budget,*,time_limit=30.,relative_gap=0.,
                   required_ids=(),excluded_ids=(),keeper_strategy="auto"):
    """Maximize summed weekly XI xP + weekly captain, with fixed 15-player squad.

    x[i] binary: squad membership; y[w,i], c[w,i] continuous in [0,1],
    constrained to membership. For binary x the y polytope is integral
    (partition quotas and cardinality); c independently maximizes the top
    squad score and the highest-scoring squad player belongs to an optimal XI.
    Thus a feasible x can be evaluated exactly by enumerating formations,
    even if the continuous solution has tied fractional y/c values.
    Required/excluded IDs are hard constraints on squad membership.
    """
    t0=perf_counter()
    gws=tuple(int(w) for w in gws)
    if not gws or len(set(gws))!=len(gws) or any(w<1 or w>38 for w in gws):
        raise ValueError("Choose distinct gameweeks from 1 to 38.")
    if not np.isfinite(budget) or budget<=0: raise ValueError("Budget must be positive.")
    if not np.isfinite(time_limit) or time_limit<=0: raise ValueError("Search time must be positive.")
    if not np.isfinite(relative_gap) or not 0<=relative_gap<1: raise ValueError("Invalid relative gap.")
    if keeper_strategy not in KEEPER_STRATEGIES: raise ValueError("Invalid goalkeeper strategy.")
    required_ids,excluded_ids=set(required_ids),set(excluded_ids)
    if required_ids & excluded_ids:
        raise ValueError("A player cannot be both required and excluded.")
    fields=[f"GW{w}" for w in gws]
    required={"player_id","player","pos","team_code","price",*fields}
    if not required<=set(pool.columns): raise ValueError("No usable candidate projections for the selected window.")
    p=pool.copy().reset_index(drop=True)
    if p.player_id.duplicated().any(): raise ValueError("Player IDs must be unique.")
    # Remove exclusions before both solves; the bench improvement cannot
    # reintroduce any of them.
    p=p.loc[~p.player_id.isin(excluded_ids)].reset_index(drop=True)
    p["reserve_only"]=_reserve_only(p)
    if (p.reserve_only & p.pos.ne("GK")).any():
        raise ValueError("Only goalkeepers can be reserve-only.")
    # Backup keepers without history are allowed but can never earn points.
    p.loc[p.reserve_only,fields]=0.
    vals=p[fields].apply(pd.to_numeric,errors="coerce").to_numpy(float)
    prices=pd.to_numeric(p.price,errors="coerce").to_numpy(float)
    valid=np.isfinite(vals).all(axis=1)&np.isfinite(prices)&(prices>0)&p.pos.isin(POSITIONS).to_numpy()&p.team_code.notna().to_numpy()
    p=p.loc[valid].reset_index(drop=True); vals=vals[valid]; prices=prices[valid]
    p["price"]=prices
    p[fields]=vals
    missing=required_ids-set(p.player_id)
    if missing:
        raise ValueError("Required players lack eligible projections: "+", ".join(map(str,sorted(missing)))+".")
    locked=p.loc[p.player_id.isin(required_ids)]
    for pos,need in POSITIONS.items():
        if locked.pos.eq(pos).sum()>need:
            raise ValueError(f"Too many required {pos} players (maximum {need}).")
    if locked.team_code.value_counts().gt(3).any():
        raise ValueError("Too many required players from one club (maximum 3).")
    if not np.allclose(prices*10,np.rint(prices*10),atol=1e-6,rtol=0):
        raise ValueError("FPL prices must use £0.1m increments.")
    units=np.rint(prices*10).astype(int)
    budget_units=int(math.floor(float(budget)*10+1e-7))
    if units[p.player_id.isin(required_ids).to_numpy()].sum()>budget_units:
        raise ValueError("Required players alone exceed the budget.")
    for pos,need in POSITIONS.items():
        if p.pos.eq(pos).sum()<need:
            raise ValueError(f"Not enough eligible {pos} players (need {need}). Lower the appearance filters or include flagged players.")
    starting_gk=p.pos.eq("GK") & ~p.reserve_only
    gl,gu={"auto":(1,2),"one":(1,1),"two":(2,2)}[keeper_strategy]
    if starting_gk.sum()<gl:
        raise ValueError(f"Not enough starting-eligible goalkeepers (need {gl}). Lower the appearance filters or change goalkeeper strategy.")
    if keeper_strategy=="one" and not p.reserve_only.any():
        raise ValueError("No reserve-only goalkeepers available with these selections.")
    n=len(p); h=len(gws); width=n*(1+2*h); ix=np.arange(n)
    ri=[];ci=[];av=[];lower=[];upper=[]
    def add(cols,coeff,lo,hi):
        cols=np.asarray(cols,dtype=int); v=np.broadcast_to(coeff,cols.shape)
        ri.extend([len(lower)]*len(cols)); ci.extend(cols.tolist()); av.extend(v.tolist())
        lower.append(lo);upper.append(hi)
    for pos,need in POSITIONS.items(): add(ix[p.pos.eq(pos)],1,need,need)
    add(ix[starting_gk],1,gl,gu)
    for club in sorted(p.team_code.unique()): add(ix[p.team_code.eq(club)],1,0,3)
    add(ix,units,0,budget_units)
    profit=np.zeros(width)
    upper_bounds=np.ones(width)
    for w in range(h):
        y=ix+n*(1+2*w); c=ix+n*(2+2*w)
        upper_bounds[y[p.reserve_only]]=0.
        upper_bounds[c[p.reserve_only]]=0.
        profit[y]=vals[:,w];profit[c]=vals[:,w]
        for i in range(n):
            add([ix[i],y[i]],[-1,1],-np.inf,0)
            add([ix[i],c[i]],[-1,1],-np.inf,0)
        add(y,1,11,11);add(c,1,1,1)
        for pos in POSITIONS: add(y[p.pos.eq(pos)],1,MIN_START[pos],MAX_START[pos])
    mat=coo_matrix((av,(ri,ci)),shape=(len(lower),width)).tocsc()
    integ=np.zeros(width,dtype=np.uint8); integ[:n]=1
    lower_bounds=np.zeros(width)
    lower_bounds[ix[p.player_id.isin(required_ids)]]=1.
    sol=milp(-profit,integrality=integ,bounds=Bounds(lower_bounds,upper_bounds),
             constraints=LinearConstraint(mat,np.asarray(lower,float),np.asarray(upper,float)),
             options={"time_limit":float(time_limit),"mip_rel_gap":float(relative_gap)})
    if sol.x is None:
        if sol.status==2:
            raise ValueError("No legal squad fits this budget, eligibility filters and player constraints. Increase the budget or relax the filters or player constraints.")
        raise RuntimeError(f"No feasible squad found. Try more search time or relax the filters. ({sol.message})")
    squad=p.loc[np.asarray(sol.x[:n])>.5].copy()
    if not _valid_squad(squad,budget_units,keeper_strategy) or not required_ids<=set(squad.player_id):
        raise RuntimeError("Solver returned an invalid squad; no result displayed.")
    # Independently reconstruct and verify the actual scoring lineups, rather
    # than showing fractional decisions on the solver's relaxed auxiliaries.
    weekly,lineups=_weekly_lineups(squad,gws)
    # Spend any remaining search time on improving players never selected.
    # Existing XI members are locked, so the primary objective cannot worsen.
    improved=_improve_unused_bench(p,squad,lineups,gws,budget_units,time_limit-(perf_counter()-t0),required_ids,keeper_strategy)
    iw,il=_weekly_lineups(improved,gws)
    if float(iw.total_xp.sum())>=float(weekly.total_xp.sum())-1e-8:
        squad,weekly,lineups=improved,iw,il
    # A non-playing, unrequired GK has no depth or scoring value in this
    # objective. Prefer the cheapest legal one without disturbing the XI.
    backup=squad.loc[squad.reserve_only & ~squad.player_id.isin(required_ids)]
    if len(backup)==1:
        other=squad.loc[~squad.player_id.isin(backup.player_id)]
        choices=p.loc[p.reserve_only & ~p.player_id.isin(other.player_id)].sort_values(["price","player_id"])
        for idx in choices.index:
            candidate=pd.concat([other,p.loc[[idx]]],ignore_index=True)
            if _valid_squad(candidate,budget_units,keeper_strategy):
                squad=candidate
                weekly,lineups=_weekly_lineups(squad,gws)
                break
    selected=set(squad.player_id)
    if not required_ids<=selected or selected & excluded_ids:
        raise RuntimeError("Solver returned a squad violating player constraints; no result displayed.")
    totals=lineups.groupby("player_id").agg(starts=("starter","sum"),captaincies=("captain","sum"),counted_xp=("counted_xp","sum"))
    squad=squad.join(totals,on="player_id")
    squad["all_fixture_xp"]=squad[fields].sum(axis=1)
    squad["_pos"]=squad.pos.map({p:i for i,p in enumerate(POSITIONS)})
    squad=squad.sort_values(["_pos","counted_xp","player_id"],ascending=[True,False,True]).drop(columns="_pos")
    total=float(weekly.total_xp.sum())
    bound=getattr(sol,"mip_dual_bound",None)
    upper_bound=max(total,-float(bound)) if bound is not None and np.isfinite(bound) else np.nan
    gap=max(0., (upper_bound-total)/max(abs(total),1e-9)) if np.isfinite(upper_bound) else np.nan
    if sol.status==0 and np.isfinite(gap) and gap<=1e-8:
        status="Proven optimal"
    elif sol.status==0:
        status="Optimal within solver tolerance"
    else:
        status="Best feasible squad found (search stopped)"
    return SquadResult(squad.reset_index(drop=True),weekly,lineups,float(budget_units)/10,
                       float(np.rint(squad.price*10).sum())/10,total,float(weekly.xi_xp.sum()),
                       float(weekly.captain_xp.sum()),upper_bound,gap,perf_counter()-t0,status,n)


def _settings_and_overrides(st):
    from fpl.data import DATA
    from fpl.player_points import parse_overrides,player_settings_editor
    if "xp_overrides" not in st.session_state:
        path=Path(DATA)/"player_overrides.csv"
        try:
            st.session_state["xp_overrides"]=parse_overrides(pd.read_csv(path,dtype={"season":str})) if path.exists() else {}
        except Exception as exc:
            st.error(f"Committed overrides invalid: {exc}")
            st.session_state["xp_overrides"]={}
    return player_settings_editor(st),st.session_state["xp_overrides"]


def render_squad_optimizer(d,season,ratings,baseline,previous,team_settings,version=None):
    import streamlit as st
    from fpl.model import project
    from fpl.player_points import build_player_rates,effective_rates,project_player_fixtures
    st.title("Squad optimizer")
    st.caption("One fixed 15-player squad, with an optimized starting XI and captain in each gameweek. Uses the same appearance-conditional player projections as the rest of the app.")
    if d["players"].empty or d["player_matches"].empty:
        st.info("Select the current season with populated player history to optimize a squad.")
        return
    upcoming=remaining_fixtures(d["fixtures"])
    if upcoming.empty:
        st.info("No unlocked future gameweeks in this dataset.")
        return
    possible=sorted(upcoming.gameweek.astype(int).unique())
    settings,overrides=_settings_and_overrides(st)
    override_count=sum(str(k[0])==str(season) for k in overrides)
    st.caption(f"Uses current sidebar team settings and player model settings above; {override_count} player override(s) for this season. Edit overrides on Player projections.")
    a,b,c=st.columns([1,1,1])
    start=a.selectbox("Start gameweek",possible,key="opt_start")
    max_h=39-start
    # Clip an existing horizon when the start shifts late in the season.
    if st.session_state.get("opt_horizon",6)>max_h:
        st.session_state["opt_horizon"]=max_h
    horizon=int(b.number_input("Gameweeks",min_value=1,max_value=max_h,value=min(6,max_h),step=1,key="opt_horizon"))
    budget=float(c.number_input("Budget (£m)",min_value=1.,max_value=300.,value=102.8,step=.1,format="%.1f",key="opt_budget"))
    gws=list(range(start,start+horizon))
    st.caption(f"GW{start}–{gws[-1]} · current purchase prices · no transfers or chips")
    keeper_strategy=st.selectbox("Goalkeeper strategy",list(KEEPER_STRATEGIES),format_func=KEEPER_STRATEGIES.get,
                                 key="opt_keeper_strategy",
                                 help="Automatically allow one starting keeper with a cheap reserve, or two starting-eligible keepers with weekly rotation. Reserve-only keepers earn no points and cannot start.")
    with st.expander("Availability filters and search settings"):
        st.caption("These are eligibility screens, not predicted minutes or future injury-return dates. Lower the filters to consider more rotation players.")
        st.caption("Goalkeepers who fail these screens remain available as non-playing reserve-only picks. At least one keeper must pass the screens or be explicitly required with valid projections.")
        hide=st.checkbox("Exclude currently unavailable players",value=True,key="opt_hide",
                         help="Exclude injured, suspended, unavailable or 0% next-round chance from the XI-eligible pool. Cheap goalkeepers may still be selected as reserve-only. Disable to consider future returns.")
        doubt=st.checkbox("Exclude flagged / doubtful players",value=False,key="opt_doubt",
                          help="Exclude FPL doubtful status or a reported next-round chance below 100%.")
        min_apps=int(st.number_input("Minimum historical appearances",0,38,3,1,key="opt_min_apps"))
        min_recent=int(st.number_input("Minimum appearances in last five club matches",0,5,3,1,key="opt_min_recent"))
        seconds=st.select_slider("Maximum solver time (seconds)",options=[10,20,30,60,90],value=30,key="opt_time")
    # Use current-season IDs, not display names: different players can share
    # a surname and IDs may refer to different players in different seasons.
    roster=d["players"].merge(d["teams"][["team_id","team_code"]],on="team_id",
                              how="inner",validate="many_to_one")
    roster=roster.loc[roster.position.isin([1,2,3,4]) &
                      pd.to_numeric(roster.price,errors="coerce").gt(0)]
    pos_names={1:"GK",2:"DEF",3:"MID",4:"FWD"}
    labels={int(r.player_id):f"{r.web_name or r.name} · {r.team_code} · {pos_names[r.position]} · £{float(r.price):.1f}m"
            for r in roster.itertuples()}
    # Make otherwise identical labels unambiguous.
    duplicates=set(pd.Series(list(labels.values()),dtype=str).loc[lambda s:s.duplicated(False)])
    labels={pid:f"{label} · ID {pid}" if label in duplicates else label for pid,label in labels.items()}
    player_options=sorted(labels,key=lambda pid:(labels[pid].casefold(),pid))
    required_key=f"opt_required_{season}"
    excluded_key=f"opt_excluded_{season}"
    with st.expander("Required / excluded players",expanded=True):
        for key in (required_key,excluded_key):
            old=st.session_state.get(key,[])
            valid=[pid for pid in old if pid in labels]
            if len(valid)!=len(old):
                st.session_state[key]=valid
                st.warning("A previously constrained player is no longer on the current roster. Review your selections.")
        required=st.multiselect("Require in 15-man squad",player_options,format_func=labels.get,
                                key=required_key,help="These players must be owned, but the optimizer can bench them in any week.")
        excluded=st.multiselect("Exclude from squad",player_options,format_func=labels.get,
                                key=excluded_key,help="These players cannot appear anywhere in the optimized squad.")
        st.caption("Required players bypass appearance and availability filters, but still need valid projections to start. A required keeper without projections may be reserve-only. All squad, club and budget rules still apply.")
    required=tuple(sorted(required))
    excluded=tuple(sorted(excluded))
    if set(required)&set(excluded):
        st.error("Remove these players from one list: "+", ".join(labels[pid] for pid in sorted(set(required)&set(excluded))))
        return
    scheduled=upcoming[upcoming.gameweek.isin(gws)]
    absent=[w for w in gws if w not in scheduled.gameweek.values]
    if absent:
        st.warning("No unlocked fixtures currently listed for "+", ".join(f"GW{w}" for w in absent)+
                   ". They count as zero pending fixture scheduling. Re-run after updates.")
    if scheduled.empty:
        st.info("There are no scheduled fixtures to optimize in this period."); return
    # Include all parameters that can affect a result. Clicking a weekly detail
    # selector is cheap; changing inputs never masquerades as a new solve.
    fingerprint=(season,version,tuple(gws),budget,hide,doubt,min_apps,min_recent,seconds,required,excluded,keeper_strategy,
                 repr(team_settings),repr(settings),repr(sorted(overrides.items())))
    if st.button("Optimize squad",type="primary",key="opt_run"):
        st.session_state.pop("opt_result",None)
        try:
            with st.spinner(f"Searching legal squads for {len(gws)} gameweek(s)…"):
                rates=build_player_rates(d["players"],d["player_matches"],d["matches"],
                                         settings=settings,previous=previous)
                eff=effective_rates(rates,overrides,season)
                teams=project(scheduled,ratings,baseline,season)
                forecasts=project_player_fixtures(eff,teams)
                pool=prepare_pool(eff,forecasts,d["teams"],gws,min_apps=min_apps,min_recent=min_recent,
                                  hide_unavailable=hide,exclude_doubtful=doubt,required_ids=required)
                missing=set(required)-set(pool.player_id)
                if missing:
                    raise ValueError("Required player(s) have no valid projection for this window: "+
                                     ", ".join(labels[pid] for pid in sorted(missing))+
                                     ". Review their history or manual overrides on Player projections.")
                result=optimize_squad(pool,gws,budget,time_limit=seconds,
                                      required_ids=required,excluded_ids=excluded,keeper_strategy=keeper_strategy)
                fixture_labels=(teams.assign(label=teams.opponent_code+" ("+teams.venue+")")
                                .sort_values("kickoff_time").groupby(["team_code","gameweek"]).label
                                .agg(" / ".join).to_dict())
                st.session_state["opt_result"]=(fingerprint,result,fixture_labels)
        except Exception as exc:
            st.error(f"Optimization failed: {exc}")
    saved=st.session_state.get("opt_result")
    if not saved or saved[0]!=fingerprint:
        st.info("Choose your period and budget, then press Optimize squad. Changing settings does not start a calculation automatically.")
        return
    _,res,fixtures=saved
    if res.status.startswith("Best feasible"):
        st.warning(res.status+". The result is legal, but a better squad may exist.")
    else:
        st.success(res.status)
    gap_text=f" · remaining gap ≤ {max(0,res.upper_bound-res.total_xp):.3f} xP ({res.gap:.2%})" if np.isfinite(res.gap) else " · no optimality bound available"
    st.caption(f"{res.candidate_count} squad candidates (including reserve-only GKs) · {res.seconds:.1f}s search{gap_text}")
    if required:
        st.caption("Required: "+", ".join(labels[pid] for pid in required))
    if excluded:
        st.caption("Excluded: "+", ".join(labels[pid] for pid in excluded))
    a,b,c,dcol=st.columns(4)
    a.metric("Total xP (incl. C)",f"{res.total_xp:.1f}")
    b.metric("xP / GW",f"{res.total_xp/len(gws):.1f}")
    c.metric("Squad cost",f"£{res.cost:.1f}m")
    dcol.metric("In the bank",f"£{res.budget-res.cost:.1f}m")
    st.caption(f"Starting XI: {res.xi_xp:.1f} xP + captaincy: {res.captain_xp:.1f} xP. Bench points and auto-substitution probabilities are not included.")
    st.subheader("Selected 15")
    overview=res.squad[["player","pos","team_code","price","starts","captaincies","all_fixture_xp","counted_xp","availability","recent_apps"]].rename(columns={
        "player":"Player","pos":"Pos","team_code":"Club","price":"£m","starts":"Starts","captaincies":"Captains",
        "all_fixture_xp":"All-fixture xP","counted_xp":"Counted xP","availability":"Status","recent_apps":"Recent apps"})
    backup=res.squad.reserve_only
    overview.loc[backup,"Status"]="Reserve only"
    overview.loc[backup,"All-fixture xP"]=np.nan
    st.dataframe(overview.style.format({"£m":"{:.1f}","All-fixture xP":"{:.2f}","Counted xP":"{:.2f}"},na_rep="—"),
                 width="stretch",hide_index=True,height=565)
    st.caption("All-fixture xP is the sum if the player is always fielded; reserve-only keepers have no usable starting projection. Counted xP includes selected starts and doubles captain's score. Reserve-only keepers cannot start or captain.")
    st.subheader("Weekly plan")
    weekly=res.weekly.rename(columns={"gameweek":"GW","formation":"Formation","captain":"Captain","vice":"Vice captain",
                                     "xi_xp":"XI xP","captain_xp":"Captain bonus","total_xp":"Total xP"})
    st.dataframe(weekly.style.format({"XI xP":"{:.2f}","Captain bonus":"{:.2f}","Total xP":"{:.2f}"}),
                 width="stretch",hide_index=True)
    if st.session_state.get("opt_detail_gw",gws[0]) not in gws: st.session_state["opt_detail_gw"]=gws[0]
    week=st.selectbox("Inspect gameweek lineup",gws,format_func=lambda w:f"GW{w}",key="opt_detail_gw")
    w=res.lineups.loc[res.lineups.gameweek.eq(week)].copy()
    w["Fixture"]=[fixtures.get((r.team_code,week),"Blank") for r in w.itertuples()]
    detail=w[["player","pos","team_code","Fixture","role","xp","counted_xp"]].rename(columns={
        "player":"Player","pos":"Pos","team_code":"Club","role":"Role","xp":"xP","counted_xp":"Counted xP"})
    st.dataframe(detail.style.format({"xP":"{:.2f}","Counted xP":"{:.2f}"}),width="stretch",hide_index=True,height=565)
    with st.expander("Full gameweek rotation matrix"):
        rot=res.lineups.copy()
        rot["cell"]=[f"{x:.2f}"+(" (C)" if cap else " (V)" if vc else "" if start else " (B)")
                     for x,cap,vc,start in zip(rot.xp,rot.captain,rot.vice,rot.starter)]
        matrix=rot.pivot(index="player_id",columns="gameweek",values="cell").reindex(res.squad.player_id)
        matrix.columns=[f"GW{w}" for w in matrix.columns]
        front=res.squad.set_index("player_id")[["player","pos","team_code"]].rename(columns={"player":"Player","pos":"Pos","team_code":"Club"})
        st.dataframe(front.join(matrix),width="stretch",hide_index=True)
    download=res.lineups.copy()
    download["fixture"]=[fixtures.get((r.team_code,r.gameweek),"Blank") for r in download.itertuples()]
    st.download_button("Download squad and weekly lineups CSV",download.to_csv(index=False).encode(),
                       file_name=f"GW{gws[0]}-{gws[-1]}_optimized_squad.csv",mime="text/csv",key="opt_export")
    st.caption("Blank gameweeks score zero; double gameweeks sum fixture projections. Prices and availability use the current snapshot. Forecasts are conditional on appearances, not guaranteed expected returns; future lineup changes, autosubs, transfers and chips are outside this calculation.")
