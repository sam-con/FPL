"""Optional Vaastav archive importer; refuses incomplete seasons or missing xG.

Example: python -m scripts.import_history --season 2025-26
You can alternatively supply a directory containing fixtures.csv, teams.csv,
players_raw.csv and gws/merged_gw.csv with --local-dir. Current live data is never overwritten.
"""
import argparse,io,json
from pathlib import Path
from urllib.request import urlopen,Request
import pandas as pd
from fpl.data import DATA,now_iso,normalize_teams,normalize_fixtures,normalize_players,player_rows,validate_and_aggregate,save_season

URL="https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/"

def read_csv(season,relative,local=None):
    if local: return pd.read_csv(Path(local)/relative,low_memory=False)
    req=Request(URL+season+"/"+relative,headers={"User-Agent":"Personal FPL projection dashboard"})
    with urlopen(req,timeout=90) as response:
        return pd.read_csv(io.BytesIO(response.read()),low_memory=False)

def import_season(season,root=DATA,local=None):
    folder=Path(root)/"seasons"/season
    if (folder/"metadata.json").exists():
        meta=json.loads((folder/"metadata.json").read_text())
        if meta.get("source")=="FPL public JSON":
            raise ValueError("Refusing to overwrite current-season live data with an archive.")
    teams=normalize_teams(read_csv(season,"teams.csv",local).to_dict("records"))
    fixtures=normalize_fixtures(read_csv(season,"fixtures.csv",local).to_dict("records"),season)
    records=read_csv(season,"gws/merged_gw.csv",local)
    must={"element","fixture","was_home","minutes","expected_goals"}
    if not must<=set(records): raise ValueError(f"Archive missing fields: {must-set(records)}")
    if len(teams)!=20 or len(fixtures)!=380 or not fixtures.finished.all():
        raise ValueError("Historical import requires a completed 380-match season.")
    # Duplicate archive rows have occurred. Collapse only equivalent canonical
    # rows; conflicts in scoring, fixture, club or venue still fail closed.
    pm=player_rows(records.to_dict("records"),fixtures,season)
    raw_count=len(pm)
    canonical=[c for c in pm.columns if c!="raw_json"]
    pm=pm.drop_duplicates(subset=canonical,keep="last")
    if pm.duplicated(["fixture_id","player_id"]).any():
        raise ValueError("Conflicting duplicate player/fixture rows in archive; inspect source.")
    matches,warnings=validate_and_aggregate(fixtures,teams,pm)
    if raw_count!=len(pm):
        warnings.append(f"Removed {raw_count-len(pm)} equivalent duplicate player/fixture rows.")
    # Required for season-to-season priors and historical player lab. Historic
    # metadata is identity/position, NOT a forecast-time availability snapshot.
    players_raw=read_csv(season,"players_raw.csv",local)
    required={"id","code","team","element_type","web_name"}
    if not required<=set(players_raw):
        raise ValueError(f"Historical player identity metadata missing: {required-set(players_raw)}")
    if players_raw.id.duplicated().any():
        raise ValueError("Duplicate archive player IDs.")
    players=normalize_players(players_raw.where(pd.notna(players_raw),None).to_dict("records"),season)
    # Historical snapshot can omit a removed player: recover its position/name
    # from the match archive without inventing a permanent code.
    missing_ids=set(pm.player_id)-set(players.player_id)
    if missing_ids:
        missing=records[records.element.isin(missing_ids)].drop_duplicates("element",keep="last")
        positions={"GKP":1,"GK":1,"DEF":2,"MID":3,"FWD":4}
        extra=[]
        for row in missing.to_dict("records"):
            pid=int(row["element"])
            club=int(pm.loc[pm.player_id.eq(pid),"team_id"].iloc[-1])
            extra.append(dict(id=pid,team=club,element_type=positions.get(row.get("position")),
                              web_name=str(row.get("name",pid))))
        players=pd.concat([players,normalize_players(extra,season)],ignore_index=True)
        warnings.append(f"{len(missing_ids)} historical players lack permanent codes; position-only fallback.")
    meta=dict(season=season,source="Vaastav archive",updated_at=now_iso(),completed_fixtures=len(matches),
              player_match_rows=len(pm),warnings=warnings,
              xg_method="Sum of archived FPL player expected_goals per fixture/team; fixture scores")
    save_season(dict(teams=teams,fixtures=fixtures,players=players,player_matches=pm,matches=matches),meta,root)
    print(f"Imported {season}: {len(matches)} matches, {len(pm)} player rows.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--season",required=True)
    p.add_argument("--data-dir",type=Path,default=DATA)
    p.add_argument("--local-dir",type=Path)
    args=p.parse_args()
    import_season(args.season,args.data_dir,args.local_dir)
if __name__=="__main__": main()
