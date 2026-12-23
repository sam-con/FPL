import tempfile,unittest
from pathlib import Path
import pandas as pd
from fpl.data import (demo_data,normalize_fixtures,normalize_teams,player_rows,
                      validate_and_aggregate,load_season,season_from_fixtures)
from scripts.refresh_data import refresh

class FakeClient:
    """Representative public endpoint schemas, no internet required."""
    def __init__(self):
        d,_=demo_data()
        self.teams=[dict(id=i,short_name=c,name=n) for i,c,n in d["teams"].itertuples(index=False,name=None)]
        self.players=[dict(id=t*100+i,team=t,web_name=f"P{t}-{i}",first_name="Test",second_name=str(i),
                           now_cost=45,element_type=2,status="a") for t in range(1,21) for i in range(1,16)]
        self.fixtures=[]
        for r in d["fixtures"].itertuples():
            finished=r.fixture_id==1
            self.fixtures.append(dict(id=r.fixture_id,event=r.gameweek,kickoff_time=r.kickoff_time.isoformat(),
                team_h=r.home_team_id,team_a=r.away_team_id,team_h_score=2 if finished else None,
                team_a_score=1 if finished else None,finished=finished))
        self.events=[dict(id=i,deadline_time=(pd.Timestamp("2026-08-15",tz="UTC")+pd.Timedelta(days=(i-1)*7)-pd.Timedelta(hours=2)).isoformat(),data_checked=False) for i in range(1,39)]
        self.calls=0;self.missing=False

    def get(self,path):
        if path=="bootstrap-static/": return {"teams":self.teams,"elements":self.players,"events":self.events}
        if path=="fixtures/":return self.fixtures
        self.calls+=1
        pid=int(path.split("/")[1]);team=pid//100;i=pid%100
        hist=[]
        for f in self.fixtures:
            if not f["finished"] or team not in (f["team_h"],f["team_a"]) or i>11:continue
            home=team==f["team_h"]
            hist.append(dict(fixture=f["id"],element=pid,was_home=home,opponent_team=f["team_a"] if home else f["team_h"],
                minutes=90,expected_goals=None if self.missing and i==1 else .10,expected_assists=.02,
                goals_scored=(f["team_h_score"] if home else f["team_a_score"]) if i==1 else 0,
                own_goals=0,total_points=2,defensive_contribution=8))
        return {"history":hist}

class DataTests(unittest.TestCase):
    def test_refresh_and_keep_last_good(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);client=FakeClient()
            d,meta=refresh(client,root)
            self.assertEqual(meta["season"],"2026-27")
            self.assertEqual(len(d["matches"]),1)
            self.assertEqual(len(d["player_matches"]),22)
            self.assertAlmostEqual(d["matches"].home_xg.iloc[0],1.1)
            self.assertEqual(client.calls,300)
            before=client.calls
            d2,_=refresh(client,root)
            self.assertEqual(client.calls,before) # no new match -> no per-player requests
            client.events[0]["data_checked"]=True
            d3,_=refresh(client,root)
            self.assertGreater(client.calls,before)
            self.assertTrue(d3["fixtures"].loc[d3["fixtures"].fixture_id.eq(1),"data_checked"].iloc[0])
            client.missing=True
            with self.assertRaises(ValueError): refresh(client,root,force=True)
            disk,_=load_season("2026-27",root)
            self.assertAlmostEqual(disk["matches"].home_xg.iloc[0],1.1)

    def test_historical_team_derived_from_fixture(self):
        c=FakeClient();fx=normalize_fixtures(c.fixtures,"2026-27",c.events)
        f=c.fixtures[0]
        # Player's current team is deliberately unrelated. Match venue + fixture defines past team.
        records=[dict(fixture=1,element=99999,was_home=True,opponent_team=f["team_a"],minutes=90,
                      expected_goals=.5)]
        row=player_rows(records,fx,"2026-27").iloc[0]
        self.assertEqual(row.team_id,f["team_h"])
        self.assertEqual(row.opponent_team_id,f["team_a"])
        records[0]["opponent_team"]=999
        with self.assertRaises(ValueError):player_rows(records,fx,"2026-27")

    def test_dedup_fail(self):
        c=FakeClient();fx=normalize_fixtures(c.fixtures,"2026-27",c.events)
        teams=normalize_teams(c.teams); f=c.fixtures[0]
        row=dict(fixture=1,element=999,was_home=True,opponent_team=f["team_a"],minutes=90,expected_goals=.5)
        pm=player_rows([row,row],fx,"2026-27")
        with self.assertRaisesRegex(ValueError,"Duplicate player"):
            validate_and_aggregate(fx,teams,pm)

if __name__=="__main__":unittest.main()
