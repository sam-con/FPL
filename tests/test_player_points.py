import unittest
import numpy as np
import pandas as pd
from fpl.player_points import (build_player_rates,effective_rates,project_player_fixtures,
                               summarize_player_fixtures,override_frame,parse_overrides)

def sample():
    players=pd.DataFrame([dict(player_id=1,team_id=1,name="Test Defender",web_name="Def",position=2,price=5.,status="a"),
                          dict(player_id=2,team_id=1,name="New Forward",web_name="New",position=4,price=4.5,status="a")])
    matches=pd.DataFrame([dict(fixture_id=1,home_team_id=1,away_team_id=2,home_goals=2,away_goals=0),
                          dict(fixture_id=2,home_team_id=2,away_team_id=1,home_goals=2,away_goals=1),
                          dict(fixture_id=3,home_team_id=1,away_team_id=2,home_goals=4,away_goals=0)])
    rows=pd.DataFrame([
        dict(player_id=1,team_id=1,fixture_id=1,minutes=90,goals_scored=1,assists=0,clean_sheets=1,goals_conceded=0,defensive_contribution=10,total_points=15),
        dict(player_id=1,team_id=1,fixture_id=2,minutes=45,goals_scored=0,assists=1,clean_sheets=0,goals_conceded=2,defensive_contribution=8,total_points=3),
        dict(player_id=1,team_id=1,fixture_id=3,minutes=0,goals_scored=0,assists=0,clean_sheets=0,goals_conceded=0,defensive_contribution=0,total_points=0)])
    team_proj=pd.DataFrame([dict(fixture_id=i,gameweek=17,kickoff_time=pd.Timestamp("2030-01-01",tz="UTC"),team_id=1,team_code="TST",
                                 opponent_code="OPP",venue="H",xg=1.5,xga=1.,clean_sheet=np.exp(-1)) for i in [4,5]])
    return players,rows,matches,team_proj

class PlayerPointsTests(unittest.TestCase):
    def test_appearance_rates_and_components(self):
        players,rows,matches,proj=sample()
        rates=build_player_rates(players,rows,matches,prior=0)
        d=rates.loc[rates.player_id.eq(1)].iloc[0]
        self.assertEqual(d.appearances,2)
        self.assertAlmostEqual(d.goal_points_per_team_goal,3)
        self.assertAlmostEqual(d.p60,.5)
        self.assertAlmostEqual(d.defcon_rate,.5)
        self.assertAlmostEqual(d.concession_rate,.5)
        self.assertAlmostEqual(d.other_per_app,.5)
        p=project_player_fixtures(effective_rates(rates,{},"2030-31"),proj)
        x=p[p.player_id.eq(1)].iloc[0]
        self.assertAlmostEqual(x.xp,1.5+4.5+2*np.exp(-1)+1-.5+.5)
        self.assertTrue(p[p.player_id.eq(2)].xp.isna().all())
        s=summarize_player_fixtures(p,[17,18]).set_index("player_id")
        self.assertAlmostEqual(s.loc[1,"GW17"],2*x.xp)
        self.assertTrue(pd.isna(s.loc[1,"GW18"]))
        self.assertTrue(pd.isna(s.loc[2,"xp"]))
    def test_overrides_roundtrip(self):
        players,rows,matches,proj=sample()
        rates=build_player_rates(players,rows,matches,prior=0)
        override={("2030-31",1):{"defcon_rate":0.75,"goal_points_per_team_goal":1.2}}
        decoded=parse_overrides(override_frame(override))
        self.assertEqual(decoded,override)
        effective=effective_rates(rates,decoded,"2030-31")
        row=effective.loc[effective.player_id.eq(1)].iloc[0]
        self.assertTrue(row.overridden)
        self.assertAlmostEqual(row.defcon_rate,.75)
        self.assertAlmostEqual(row.goal_points_per_team_goal,1.2)
        unchanged=effective_rates(rates,decoded,"2031-32")
        self.assertAlmostEqual(unchanged.loc[unchanged.player_id.eq(1),"defcon_rate"].iloc[0],.5)
        with self.assertRaises(ValueError):
            parse_overrides(pd.DataFrame([{"season":"2030-31","player_id":1,"defcon_rate":1.1}]))

if __name__=="__main__": unittest.main()
