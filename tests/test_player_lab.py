import unittest
import pandas as pd
import numpy as np
from fpl.data import demo_data
from fpl.model import Settings
from fpl.player_lab import rolling_player_backtest,split_player_batches,evaluate_players
from fpl.player_points import PlayerSettings

def test_dataset():
    data,_=demo_data()
    data["matches"]=data["matches"].loc[data["matches"].gameweek.le(7)].copy()
    players=[]
    for club in data["teams"].team_id:
        players.append(dict(player_id=club,player_code=1000+club,team_id=club,name=f"P{club}",web_name=f"P{club}",position=3))
    rows=[]
    for f in data["matches"].itertuples():
        for club,gs,ga in [(f.home_team_id,f.home_goals,f.away_goals),(f.away_team_id,f.away_goals,f.home_goals)]:
            rows.append(dict(player_id=club,team_id=club,fixture_id=f.fixture_id,minutes=90,goals_scored=gs,assists=0,
                 clean_sheets=int(ga==0),goals_conceded=ga,total_points=2+5*gs+int(ga==0),
                 defensive_contribution=1,expected_goals=max(gs,.1),expected_assists=.1,saves=0,bonus=0,yellow_cards=0,red_cards=0,own_goals=0,penalties_saved=0,penalties_missed=0))
    data["players"]=pd.DataFrame(players)
    data["player_matches"]=pd.DataFrame(rows)
    return data

class PlayerLabTests(unittest.TestCase):
    def test_rolling_comparison_no_future_player_data(self):
        data=test_dataset()
        settings=Settings(opponent_adjusted=True)
        variants={"old":PlayerSettings(0,0,5,0,scoring_model="residual"),"new":PlayerSettings()}
        p=rolling_player_backtest(data,"DEMO",settings,variants,min_matches=10)
        self.assertFalse(p.empty)
        self.assertEqual(p.groupby("model").size().nunique(),1)
        self.assertTrue(p.appearances.ge(1).all())
        first=int(p.gameweek.min())
        first_fixtures=set(data["matches"].loc[data["matches"].gameweek.eq(first),"fixture_id"])
        changed=data.copy()
        changed["player_matches"]=data["player_matches"].copy()
        mask=changed["player_matches"].fixture_id.isin(first_fixtures)
        changed["player_matches"].loc[mask,"goals_scored"]+=10
        changed["player_matches"].loc[mask,"bonus"]=3
        changed["player_matches"].loc[mask,"red_cards"]=1
        q=rolling_player_backtest(changed,"DEMO",settings,variants,min_matches=10)
        keys=["player_id","fixture_id","model"]
        a=p[p.gameweek.eq(first)].sort_values(keys)
        b=q[q.gameweek.eq(first)].sort_values(keys)
        np.testing.assert_allclose(a.xp,b.xp)
        earlier,late=split_player_batches(p)
        self.assertFalse(late.empty)
        self.assertLess(earlier.gameweek.max(),late.gameweek.min())
        self.assertTrue(np.isfinite(evaluate_players(p)["rmse"]))

    def test_no_history_at_high_minimum(self):
        data=test_dataset()
        p=rolling_player_backtest(data,"DEMO",Settings(),{"new":PlayerSettings()},min_matches=10,min_apps=20)
        self.assertTrue(p.empty)

if __name__=="__main__": unittest.main()
