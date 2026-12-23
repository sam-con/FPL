"""Refresh the current FPL season without requiring an API key.

Public FPL endpoints are unofficial and schema may change. The job fails
closed on incomplete match coverage. Do not use high concurrency or retries
against a rate-limited endpoint; a failed job leaves the previous snapshot.
"""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.error import HTTPError,URLError
import pandas as pd
from fpl.data import (DATA,PM_COLS,now_iso,season_from_fixtures,normalize_teams,
    normalize_fixtures,normalize_players,player_rows,validate_and_aggregate,load_season,save_season)
from fpl.model import load_settings,fit_strengths,project,eligible_history

BASE="https://fantasy.premierleague.com/api/"

class Client:
    def __init__(self,delay=.25):
        self.delay=max(.1,delay)
    def get(self,path):
        for attempt in range(4):
            time.sleep(self.delay)
            try:
                req=Request(BASE+path,headers={"User-Agent":"Personal FPL projection dashboard (data refresh)",
                            "Accept":"application/json"})
                with urlopen(req,timeout=30) as response:
                    return json.load(response)
            except HTTPError as exc:
                if exc.code not in (429,500,502,503,504) or attempt==3: raise
                retry=exc.headers.get("Retry-After","")
                pause=min(120,max(2**(attempt+1),float(retry) if retry.isdigit() else 0))
                print(f"FPL HTTP {exc.code}; retrying in {pause}s",flush=True)
                time.sleep(pause)
            except (URLError,TimeoutError) as exc:
                if attempt==3: raise
                time.sleep(2**(attempt+1))

def signature(row):
    return tuple(str(row[c]) for c in ["home_team_id","away_team_id","home_goals","away_goals","finished","data_checked","gameweek","kickoff_time"])

def refresh(client, root=DATA, force=False):
    boot=client.get("bootstrap-static/")
    raw_fixtures=client.get("fixtures/")
    if not isinstance(raw_fixtures,list) or not raw_fixtures:
        raise ValueError("Invalid FPL fixtures response.")
    season=season_from_fixtures(raw_fixtures)
    teams=normalize_teams(boot["teams"])
    fixtures=normalize_fixtures(raw_fixtures,season,boot["events"])
    players=normalize_players(boot["elements"],season)
    if len(teams)!=20 or len(fixtures)!=380 or len(players)<300:
        raise ValueError(f"Unexpected league data shape: {len(teams)} teams, {len(fixtures)} fixtures, {len(players)} players.")
    old=None
    if (Path(root)/"seasons"/season/"metadata.json").exists():
        old,old_meta=load_season(season,root)
        if old_meta.get("source")!="FPL public JSON":
            print("Replacing archive with live FPL data; performing full backfill.")
            old=None
    current=fixtures.loc[fixtures.finished]
    done=set(current.fixture_id)
    if old is None or force:
        target=done
        candidates=set(players.player_id) if target else set()
        if old is not None:
            candidates|=set(old["player_matches"].player_id)
        remain=pd.DataFrame(columns=PM_COLS)
    else:
        prev=old["fixtures"].set_index("fixture_id")
        target={int(r.fixture_id) for _,r in current.iterrows()
                if r.fixture_id not in prev.index or signature(r)!=signature(prev.loc[r.fixture_id])}
        # Also fetch any previously missing match data, e.g. previously failed/partial run.
        target |= done-set(old["matches"].fixture_id)
        affected=fixtures.loc[fixtures.fixture_id.isin(target)]
        clubs=set(affected.home_team_id)|set(affected.away_team_id)
        previous_matches=old["player_matches"]
        candidates=set(players.loc[players.team_id.isin(clubs),"player_id"])
        # Include players moved/released since the previous roster snapshot.
        if not old["players"].empty:
            candidates |= set(old["players"].loc[old["players"].team_id.isin(clubs),"player_id"])
        candidates |= set(previous_matches.loc[previous_matches.fixture_id.isin(target),"player_id"])
        # Keep completed, unchanged fixture rows only.
        remain=previous_matches.loc[previous_matches.fixture_id.isin(done-target)].copy()
    print(f"{season}: {len(done)} completed fixtures; refreshing {len(target)} fixtures, {len(candidates)} player histories.",flush=True)
    collected=[]
    # A season's old players should generally still be in bootstrap; if an ID is
    # not returned and the API 404s during incremental refresh, keep its old
    # affected rows, then validate. Any other error stops the job.
    active=set(players.player_id)
    for i,pid in enumerate(sorted(candidates),1):
        try:
            records=client.get(f"element-summary/{int(pid)}/")["history"]
        except HTTPError as exc:
            if exc.code==404 and pid not in active and old is not None:
                prior=old["player_matches"]
                collected.append(prior.loc[prior.player_id.eq(pid)&prior.fixture_id.isin(target)])
                continue
            raise
        frame=player_rows(records,fixtures,season,player_id=pid)
        if not frame.empty: collected.append(frame.loc[frame.fixture_id.isin(target)])
        if i%50==0: print(f"  {i}/{len(candidates)} histories",flush=True)
    pieces=[p for p in [remain,*collected] if not p.empty]
    pm=pd.concat(pieces,ignore_index=True) if pieces else pd.DataFrame(columns=PM_COLS)
    pm=pm.sort_values(["fixture_id","player_id"]).reset_index(drop=True)
    matches,warnings=validate_and_aggregate(fixtures,teams,pm)
    frames={"teams":teams,"fixtures":fixtures,"players":players,"player_matches":pm,"matches":matches}
    meta=dict(season=season,source="FPL public JSON",updated_at=now_iso(),
              completed_fixtures=len(matches),player_match_rows=len(pm),warnings=warnings,
              xg_method="Sum of FPL player expected_goals per fixture/team; official fixture scores")
    save_season(frames,meta,root)
    archive_next_gw(frames,meta,root)
    print(f"Published {len(matches)} validated matches and {len(pm)} player rows; {len(warnings)} warning(s).",flush=True)
    return frames,meta


def archive_next_gw(frames,meta,root=DATA,now=None):
    now=pd.Timestamp(now or datetime.now(timezone.utc))
    fx=frames["fixtures"]
    next_gws=fx.loc[~fx.finished & fx.deadline_time.notna() & fx.deadline_time.gt(now)]
    if next_gws.empty: return
    deadline=next_gws.deadline_time.min()
    upcoming=next_gws.loc[next_gws.deadline_time.eq(deadline)]
    gw=int(upcoming.gameweek.iloc[0])
    hist=eligible_history(frames["matches"],now)
    if len(hist)<50: return
    settings=load_settings()
    r,b=fit_strengths(hist,frames["teams"],settings)
    p=project(upcoming,r,b,meta["season"])
    p["forecast_generated_at"]=now.isoformat()
    p["forecast_cutoff"]=deadline.isoformat()
    p["settings_json"]=json.dumps(settings.dict(),sort_keys=True)
    p["training_matches"]=len(hist)
    directory=Path(root)/"snapshots"/meta["season"]
    directory.mkdir(parents=True,exist_ok=True)
    p.to_parquet(directory/f"GW{gw:02d}.parquet",index=False)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force",action="store_true",help="Full current-season reconciliation/backfill.")
    ap.add_argument("--delay",type=float,default=.25,help="Minimum delay between public API requests in seconds.")
    ap.add_argument("--data-dir",type=Path,default=DATA)
    args=ap.parse_args()
    refresh(Client(args.delay),args.data_dir,args.force)

if __name__=="__main__": main()
