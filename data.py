"""Canonical dataset schema, validation, storage and deterministic demo data."""
import json
import math
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"
TABLES=("teams","fixtures","players","player_matches","matches")
PLAYER_STATS=["minutes","goals_scored","assists","expected_goals","expected_assists",
              "expected_goals_conceded","clean_sheets","goals_conceded","own_goals",
              "penalties_saved","penalties_missed","saves","bonus","bps","total_points",
              "yellow_cards","red_cards","starts","defensive_contribution",
              "clearances_blocks_interceptions","tackles","recoveries"]
FIX_COLS=["season","fixture_id","gameweek","kickoff_time","deadline_time","home_team_id",
          "away_team_id","home_goals","away_goals","finished","data_checked"]
PM_COLS=["season","fixture_id","player_id","team_id","gameweek","was_home","opponent_team_id",*PLAYER_STATS,"raw_json"]


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def season_from_fixtures(rows):
    dates=pd.to_datetime([r.get("kickoff_time") for r in rows],utc=True,errors="coerce").dropna()
    if len(dates)==0:
        raise ValueError("FPL returned no kickoff dates.")
    first=dates.min()
    year=first.year if first.month>=7 else first.year-1
    return f"{year}-{str(year+1)[-2:]}"


def boolval(v):
    if isinstance(v,str): return v.lower()=="true" or v=="1"
    return bool(v) if not pd.isna(v) else False


def normalize_teams(rows):
    df=pd.DataFrame(rows)
    return df.rename(columns={"id":"team_id","short_name":"team_code","name":"team_name"})[
        ["team_id","team_code","team_name"]].astype({"team_id":int})


def normalize_fixtures(rows, season, events=None):
    lookup={int(e["id"]):e for e in (events or [])}
    out=[]
    for r in rows:
        event=r.get("event")
        e=lookup.get(int(event),{}) if event is not None and not pd.isna(event) else {}
        out.append(dict(season=season,fixture_id=int(r["id"]),gameweek=event,
            kickoff_time=r.get("kickoff_time"),deadline_time=e.get("deadline_time"),
            home_team_id=int(r["team_h"]),away_team_id=int(r["team_a"]),
            home_goals=r.get("team_h_score"),away_goals=r.get("team_a_score"),
            finished=boolval(r.get("finished",False)),
            data_checked=boolval(e.get("data_checked",r.get("finished",False)))))
    df=pd.DataFrame(out,columns=FIX_COLS)
    df["gameweek"]=pd.to_numeric(df.gameweek,errors="coerce").astype("Int64")
    for c in ["home_goals","away_goals"]:
        df[c]=pd.to_numeric(df[c],errors="coerce")
    df["kickoff_time"]=pd.to_datetime(df.kickoff_time,utc=True,errors="coerce")
    df["deadline_time"]=pd.to_datetime(df.deadline_time,utc=True,errors="coerce")
    return df


def normalize_players(rows, season):
    out=[]
    for r in rows:
        out.append(dict(season=season,player_id=int(r["id"]),team_id=int(r["team"]),
          player_code=r.get("code"),name=" ".join(str(r.get(k,"")) for k in ["first_name","second_name"]).strip(),
          web_name=r.get("web_name"),position=r.get("element_type"),price=(r.get("now_cost") or 0)/10,
          status=r.get("status"),news=r.get("news"),raw_json=json.dumps(r,default=str,ensure_ascii=False)))
    return pd.DataFrame(out,columns=["season","player_id","team_id","player_code","name","web_name","position","price","status","news","raw_json"])


def player_rows(records,fixtures,season,player_id=None):
    fix=fixtures.set_index("fixture_id")
    out=[]
    for r in records:
        fid=r.get("fixture")
        if fid is None or pd.isna(fid) or int(fid) not in fix.index: continue
        f=fix.loc[int(fid)]
        if not f.finished: continue
        p=player_id if player_id is not None else r.get("element")
        if p is None or pd.isna(p): continue
        if pd.isna(r.get("was_home")):
            raise ValueError(f"Missing home/away flag for player {p}, fixture {fid}.")
        home=boolval(r["was_home"])
        team=int(f.home_team_id if home else f.away_team_id)
        other=int(f.away_team_id if home else f.home_team_id)
        if r.get("opponent_team") is not None and not pd.isna(r["opponent_team"]):
            if int(r["opponent_team"])!=other:
                raise ValueError(f"Player {p} fixture {fid}: inconsistent opponent.")
        row=dict(season=season,fixture_id=int(fid),player_id=int(p),team_id=team,
                 gameweek=f.gameweek,was_home=home,opponent_team_id=other,
                 raw_json=json.dumps(r,default=str,ensure_ascii=False))
        for c in PLAYER_STATS:
            row[c]=pd.to_numeric(r.get(c),errors="coerce")
        out.append(row)
    return pd.DataFrame(out,columns=PM_COLS)


def validate_and_aggregate(fixtures, teams, player_matches):
    required=set(teams.team_id)
    if len(required)!=len(teams) or not required: raise ValueError("Invalid or duplicate teams.")
    if fixtures.fixture_id.duplicated().any(): raise ValueError("Duplicate fixture IDs.")
    if not set(fixtures.home_team_id).union(fixtures.away_team_id)<=required:
        raise ValueError("Fixture maps to unknown team.")
    if (fixtures.home_team_id==fixtures.away_team_id).any(): raise ValueError("Self fixture.")
    if player_matches.duplicated(["fixture_id","player_id"]).any(): raise ValueError("Duplicate player/fixture rows.")
    finished=fixtures.loc[fixtures.finished].copy()
    if finished[["home_goals","away_goals","kickoff_time"]].isna().any().any():
        raise ValueError("Finished fixture missing scores or kickoff.")
    if (finished[["home_goals","away_goals"]]<0).any().any(): raise ValueError("Negative goal count.")
    warnings=[]; out=[]
    for f in finished.itertuples(index=False):
        pm=player_matches.loc[player_matches.fixture_id.eq(f.fixture_id)]
        scores=[]; own=[]; xgs=[]
        for team in (f.home_team_id,f.away_team_id):
            side=pm.loc[pm.team_id.eq(team)&pm.minutes.gt(0)]
            # Fail closed for obviously incomplete or missing xG inputs.
            minutes=side.minutes.sum()
            min_minutes=780 if side.red_cards.fillna(0).sum()>0 or side.red_cards.isna().all() else 950
            if len(side)<9 or not min_minutes<=minutes<=1150:
                raise ValueError(f"Fixture {f.fixture_id}, team {team}: incomplete player coverage ({len(side)} players, {minutes} minutes).")
            if side.expected_goals.isna().any() or (side.expected_goals<0).any() or not np.isfinite(side.expected_goals).all():
                raise ValueError(f"Fixture {f.fixture_id}, team {team}: missing/invalid xG.")
            xgs.append(float(side.expected_goals.sum()))
            scores.append(side.goals_scored.sum(min_count=1))
            own.append(side.own_goals.sum(min_count=1))
        if not any(pd.isna(v) for v in scores+own):
            if scores[0]+own[1]!=f.home_goals or scores[1]+own[0]!=f.away_goals:
                warnings.append(f"Fixture {f.fixture_id}: player goal/own-goal tally differs from official fixture score.")
        row={c:getattr(f,c) for c in FIX_COLS}
        row.update(home_xg=xgs[0],away_xg=xgs[1])
        out.append(row)
    return pd.DataFrame(out,columns=FIX_COLS+["home_xg","away_xg"]),warnings


def load_season(season, root=DATA):
    folder=Path(root)/"seasons"/season
    meta=json.loads((folder/"metadata.json").read_text())
    frames={name:pd.read_parquet(folder/f"{name}.parquet") for name in TABLES}
    return frames,meta


def seasons(root=DATA):
    p=Path(root)/"seasons"
    if not p.exists(): return []
    return sorted([x.name for x in p.iterdir() if x.is_dir() and (x/"metadata.json").exists()])


def save_season(frames,meta,root=DATA):
    """Validate first; stage complete set, then replace the season directory.
    The GitHub workflow commits only after this function returns successfully.
    """
    import tempfile,shutil,os
    base=Path(root)/"seasons";base.mkdir(parents=True,exist_ok=True)
    season=meta["season"]
    folder=base/season
    stage=Path(tempfile.mkdtemp(prefix="staged-",dir=base))
    backup=base/f".{season}.backup"
    try:
        for name in TABLES:
            frames[name].to_parquet(stage/f"{name}.parquet",index=False)
        (stage/"metadata.json").write_text(json.dumps(meta,indent=2,default=str)+"\n")
        if backup.exists(): shutil.rmtree(backup)
        if folder.exists(): os.replace(folder,backup)
        try: os.replace(stage,folder)
        except BaseException:
            if backup.exists(): os.replace(backup,folder)
            raise
        if backup.exists(): shutil.rmtree(backup)
    finally:
        if stage.exists(): shutil.rmtree(stage)


def load_odds(path=DATA/"bookmaker_odds.csv"):
    columns=["season","gameweek","team_code","fixture_id","probability"]
    if not Path(path).exists(): return pd.DataFrame(columns=columns)
    odds=pd.read_csv(path,dtype={"season":str,"team_code":str})
    if not set(columns)<=set(odds): raise ValueError("Bookmaker CSV missing required columns.")
    return odds


def demo_data():
    """Synthetic data for preview/testing, never treated as live FPL data."""
    rng=np.random.default_rng(427)
    names=["Arsenal","Aston Villa","Bournemouth","Brentford","Brighton","Chelsea","Coventry",
        "Crystal Palace","Everton","Fulham","Hull","Ipswich","Leeds","Liverpool","Man City",
        "Man Utd","Newcastle","Nottingham Forest","Tottenham","Sunderland"]
    codes="ARS AVL BOU BRE BHA CHE COV CRY EVE FUL HUL IPS LEE LIV MCI MUN NEW NFO TOT SUN".split()
    teams=pd.DataFrame({"team_id":range(1,21),"team_code":codes,"team_name":names})
    att=rng.uniform(.68,1.35,20);defn=rng.uniform(.68,1.35,20)
    rotation=list(range(1,21)); pairs=[]
    for gw in range(1,20):
        for j in range(10):
            a,b=rotation[j],rotation[-1-j]
            if (gw+j)%2: a,b=b,a
            pairs.append((gw,a,b))
        rotation=[rotation[0],rotation[-1],*rotation[1:-1]]
    pairs += [(gw+19,a,h) for gw,h,a in pairs]
    rows=[]; match_rows=[]
    for fid,(gw,h,a) in enumerate(pairs,1):
        dt=pd.Timestamp("2026-08-15",tz="UTC")+pd.Timedelta(days=(gw-1)*7,hours=fid%3)
        finished=gw<=16
        mu_h=1.55*att[h-1]*defn[a-1];mu_a=1.28*att[a-1]*defn[h-1]
        row=dict(season="DEMO",fixture_id=fid,gameweek=gw,kickoff_time=dt,
          deadline_time=pd.Timestamp("2026-08-15",tz="UTC")+pd.Timedelta(days=(gw-1)*7)-pd.Timedelta(hours=2),
          home_team_id=h,away_team_id=a,home_goals=float(rng.poisson(mu_h)) if finished else np.nan,
          away_goals=float(rng.poisson(mu_a)) if finished else np.nan,finished=finished,data_checked=finished)
        rows.append(row)
        if finished:
            match_rows.append(dict(**row,home_xg=max(.05,float(rng.normal(mu_h,.38))),
                away_xg=max(.05,float(rng.normal(mu_a,.38)))))
    return {"teams":teams,"fixtures":pd.DataFrame(rows),"matches":pd.DataFrame(match_rows),
            "players":pd.DataFrame(),"player_matches":pd.DataFrame(columns=PM_COLS)},{
            "season":"DEMO","source":"Synthetic example — not real football data","updated_at":"Demo only","warnings":[]}
