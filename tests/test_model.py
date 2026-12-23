import unittest
import numpy as np
import pandas as pd
from fpl.data import demo_data,load_odds
from fpl.model import (Settings,fit_strengths,project,rolling_backtest,eligible_history,
                       evaluate,attach_odds,split_batches,tuning_candidates)

class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d,_=demo_data()

    def test_workbook_exact(self):
        d=self.d;s=Settings()
        r,b=fit_strengths(d["matches"],d["teams"],s)
        m=d["matches"]
        h=m.loc[m.home_team_id.eq(1)];a=m.loc[m.away_team_id.eq(1)]
        goals=h.home_goals.sum()+a.away_goals.sum()
        xg=h.home_xg.sum()+a.away_xg.sum()
        expected=((1-s.xg_weight)*goals+s.xg_weight*xg)/(len(h)+len(a))/b["blend_baseline"]
        self.assertAlmostEqual(r.loc[r.team_id.eq(1),"attack"].iloc[0],expected)
        self.assertAlmostEqual(b["goal_baseline"],(m.home_goals.sum()+m.away_goals.sum())/(2*len(m)))
        p=project(d["fixtures"].iloc[[160]],r,b,"DEMO")
        self.assertEqual(len(p),2)
        self.assertAlmostEqual(p.xg.iloc[0],p.xga.iloc[1])
        self.assertAlmostEqual(p.clean_sheet.iloc[0],np.exp(-p.xga.iloc[0]))
        self.assertAlmostEqual(p.xg.iloc[0],(b["goal_baseline"]+s.home_advantage)*p.attack.iloc[0]*p.opponent_concession.iloc[0])

    def test_joint_fit_and_recency(self):
        d=self.d
        raw,_=fit_strengths(d["matches"],d["teams"],Settings())
        adj,b=fit_strengths(d["matches"],d["teams"],Settings(half_life=10,opponent_adjusted=True))
        self.assertTrue(b["converged"])
        self.assertAlmostEqual(float(adj.attack.mean()),1)
        self.assertAlmostEqual(float(adj.concession.mean()),1)
        self.assertTrue((adj.effective_matches<=adj.played+1e-8).all())
        self.assertFalse(np.allclose(raw.attack,adj.attack))
        self.assertTrue((adj.attack>0).all())

    def test_no_lookahead(self):
        d=self.d;s=Settings()
        p=rolling_backtest(d["matches"],d["teams"],s,"DEMO",last_n=10)
        self.assertGreater(len(p),0)
        self.assertTrue((p.training_matches>=50).all())
        for gw,q in p.groupby("gameweek"):
            cutoff=pd.Timestamp(q.forecast_cutoff.iloc[0])
            hist=eligible_history(d["matches"],cutoff)
            self.assertFalse(hist.fixture_id.isin(q.fixture_id).any())
            self.assertEqual(len(hist),q.training_matches.iloc[0])
            self.assertTrue((pd.to_datetime(q.kickoff_time,utc=True)>cutoff).all())
        earlier,later=split_batches(p)
        self.assertLess(pd.to_datetime(earlier.forecast_cutoff).max(),pd.to_datetime(later.forecast_cutoff).min())
        m=evaluate(p)
        self.assertEqual(m["n"],len(p));self.assertTrue(0<=m["cs_brier"]<=1)
        self.assertGreaterEqual(m["poisson_deviance"],0)
        self.assertEqual(len(list(tuning_candidates(s))),27)

    def test_odds_and_double_gameweek(self):
        p=pd.DataFrame({"season":["X","X","X"],"gameweek":[17,17,17],
            "team_code":["ARS","ARS","LIV"],"fixture_id":[1,2,3],"clean_sheet":[.3,.4,.5]})
        odds=pd.DataFrame({"season":["X","X","X"],"gameweek":[17,17,17],
            "team_code":["ARS","ARS","LIV"],"fixture_id":[None,2,None],"probability":[.4,.42,.55]})
        a=attach_odds(p,odds)
        self.assertTrue(np.isnan(a.market_cs.iloc[0]))
        self.assertAlmostEqual(a.market_cs.iloc[1],.42)
        self.assertAlmostEqual(a.market_cs.iloc[2],.55)

    def test_default_market_seed(self):
        odds=load_odds()
        self.assertEqual(odds.groupby("gameweek").size().to_dict(),{15:20,16:20,17:20})
        self.assertEqual(len(odds),60)

    def test_double_fixture_projection(self):
        d=self.d
        r,b=fit_strengths(d["matches"],d["teams"],Settings())
        fx=d["fixtures"].loc[~d["fixtures"].finished].iloc[:11].copy()
        first=fx.iloc[0].home_team_id
        fx.iloc[-1,fx.columns.get_loc("gameweek")]=fx.iloc[0].gameweek
        fx.iloc[-1,fx.columns.get_loc("home_team_id")]=first
        # model projects both fixture IDs independently, not one team/GW key.
        p=project(fx,r,b,"DEMO")
        self.assertEqual(len(p),22)
        self.assertEqual(p.loc[p.team_id.eq(first)].fixture_id.nunique(),2)

if __name__=="__main__":unittest.main()
