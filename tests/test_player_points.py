import unittest
import numpy as np
import pandas as pd
from fpl.player_points import (build_player_rates,effective_rates,project_player_fixtures,
                               summarize_player_fixtures,override_frame,parse_overrides,PlayerSettings,COMPONENTS,scoring_history)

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
        rates=build_player_rates(players,rows,matches,settings=PlayerSettings(prior_matches=0,scoring_model="residual"))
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


class RevisedPlayerPointsTests(unittest.TestCase):
    def test_blend_and_stable_player_prior(self):
        from fpl.player_points import PlayerSettings, previous_player_totals
        players,rows,matches,_=sample()
        players["player_code"]=[111,222]
        rows["expected_goals"]=[.4,.2,0]
        rows["expected_assists"]=[.2,.3,0]
        matches["home_xg"]=[1.5,2.,3.]
        matches["away_xg"]=[.5,1.,1.]
        # FPL assist calibration = 1 / (.2 + .3) = 2.0; xatt=6*.6+3*1=6.6.
        r=build_player_rates(players,rows,matches,settings=PlayerSettings(.75,0,0,0))
        self.assertAlmostEqual(r.loc[r.player_id.eq(1),"goal_points_per_team_goal"].iloc[0],
                               (.25*9+.75*6.6)/(.25*3+.75*2.5))
        # Prior is same permanent code, not season-local ID. Old rates are
        # intentionally unlike current positional rates.
        old=pd.DataFrame([dict(player_code=111,pos="DEF",n=10,m=10.,att=50.,xatt=50.,gf=10.,txg=10.)])
        q=build_player_rates(players,rows,matches,settings=PlayerSettings(0,.5,5,0),previous_totals=old)
        d=q.loc[q.player_id.eq(1)].iloc[0]
        expected=(9+5*(.5*9/1.5+.5*50/10))/(3+5*(.5*3/1.5+.5*10/10))
        self.assertAlmostEqual(d.goal_points_per_team_goal,expected)
        self.assertTrue(d.previous_prior_used)
        self.assertEqual(d.previous_apps,10)
        mismatched=old.assign(pos="MID")
        q=build_player_rates(players,rows,matches,settings=PlayerSettings(0,.5,5,0),previous_totals=mismatched)
        self.assertFalse(q.loc[q.player_id.eq(1),"previous_prior_used"].iloc[0])

    def test_goalkeeper_saves_not_double_counted(self):
        from fpl.player_points import PlayerSettings
        players,rows,matches,proj=sample()
        players=players.iloc[:1].assign(position=1)
        rows=rows.iloc[:2].assign(minutes=90,goals_scored=0,assists=0,clean_sheets=[1,0],
            goals_conceded=[0,2],saves=[3,6],total_points=[7,3],expected_goals=0.,expected_assists=0.)
        matches=matches.assign(home_xg=[1.,2.,1.],away_xg=[1.,1.,1.])
        for weight in [0,1]:
            rates=build_player_rates(players,rows,matches,settings=PlayerSettings(0,0,0,weight,"legacy","residual"))
            x=rates.iloc[0]
            self.assertAlmostEqual(x.save_points_per_app,1.5)
            self.assertAlmostEqual(x.save_points_per_xga,1)
            self.assertAlmostEqual(x.other_per_app,1.5)
            p=project_player_fixtures(effective_rates(rates,{},"2026-27"),proj.assign(xga=3.))
            self.assertAlmostEqual(p.iloc[0].other_xp,0.)
            self.assertAlmostEqual(p.iloc[0].save_xp,1.5 if weight==0 else 3.)

    def test_revised_keeper_poisson_scoring_and_overrides(self):
        from fpl.player_points import PlayerSettings,expected_save_points,expected_concession_points
        from scipy.stats import poisson
        from dataclasses import replace
        self.assertEqual(PlayerSettings().keeper_model,"matchup")
        k=np.arange(100)
        np.testing.assert_allclose(expected_save_points([0,3]),[0,np.sum((k//3)*poisson.pmf(k,3))])
        np.testing.assert_allclose(expected_concession_points([0,3]),[0,-np.sum((k//2)*poisson.pmf(k,3))])
        players,rows,matches,proj=sample()
        players=players.iloc[:1].assign(position=1)
        rows=rows.iloc[:2].assign(minutes=90,goals_scored=0,assists=0,clean_sheets=[1,0],
            goals_conceded=[0,2],saves=[3,6],bonus=[3,0],total_points=[10,3],
            expected_goals=0.,expected_assists=0.)
        matches=matches.assign(home_xg=[1.,2.,1.],away_xg=[1.,1.,1.])
        settings=PlayerSettings(0,0,0,1,scoring_model="residual")
        rates=build_player_rates(players,rows,matches,settings=settings)
        proj=proj.assign(opponent_id=2)
        def score(r,overrides={}):
            return project_player_fixtures(effective_rates(r,overrides,"2026-27"),proj).iloc[0]
        # Two matches are not enough for the save-volume fit.
        self.assertAlmostEqual(score(rates).save_xp,1.5)
        rates.attrs["keeper_save_model"]={"baseline":3.,"home_advantage":0.,
            "attack":{1:1.,2:1.},"concession":{1:1.,2:1.}}
        x=score(rates)
        self.assertAlmostEqual(x.keeper_expected_saves,3.)
        self.assertAlmostEqual(x.save_xp,expected_save_points(3))
        self.assertAlmostEqual(x.conceded_xp,expected_concession_points(1))
        self.assertAlmostEqual(x.other_xp,3*np.exp(-1))
        self.assertAlmostEqual(x.keeper_bonus_xp,x.other_xp)
        self.assertAlmostEqual(x.xp,2+4*np.exp(-1)+x.save_xp+x.conceded_xp+x.other_xp)
        y=score(rates,{("2026-27",1):{"concession_rate":.4,"save_points_per_xga":.6,"other_per_app":4.}})
        self.assertAlmostEqual(y.conceded_xp,-.4)
        self.assertAlmostEqual(y.save_xp,.6)
        self.assertAlmostEqual(y.other_xp,2.5)
        old=build_player_rates(players,rows,matches,settings=replace(settings,keeper_model="legacy"))
        self.assertAlmostEqual(score(old).save_xp,1.)
        missing=build_player_rates(players,rows.drop(columns="saves"),matches,settings=settings)
        self.assertEqual(score(missing).save_xp,0.)
        self.assertEqual(score(missing).keeper_save_source,"Combined historical Other")

    def test_availability_and_manual_exclusion(self):
        players,rows,matches,proj=sample()
        players.loc[0,"status"]="i"
        players.loc[0,"news"]="Injured"
        matches["gameweek"]=[1,2,3]
        matches["kickoff_time"]=pd.date_range("2026-08-01",periods=3,tz="UTC")
        rates=build_player_rates(players,rows,matches,prior=0)
        r=rates.loc[rates.player_id.eq(1)].iloc[0]
        self.assertTrue(r.unavailable)
        self.assertEqual(r.recent_apps,2)
        self.assertEqual(r.recent_fixtures,3)
        self.assertEqual(r.last_app_gw,2)
        override={("2030-31",1):{"excluded_gameweeks":(17,)}}
        self.assertEqual(parse_overrides(override_frame(override)),override)
        p=project_player_fixtures(effective_rates(rates,override,"2030-31"),proj)
        q=p[p.player_id.eq(1)]
        self.assertTrue(q.xp.eq(0).all())
        self.assertTrue(q.conditional_xp.gt(0).all())
        self.assertTrue(q.manual_excluded.all())
        p=project_player_fixtures(effective_rates(rates,{},"2030-31"),proj)
        self.assertTrue(p.loc[p.player_id.eq(1),"xp"].gt(0).all())
        with self.assertRaises(ValueError):
            parse_overrides(pd.DataFrame([{"season":"2030-31","player_id":1,"excluded_gameweeks":"17;99"}]))

class ExplicitEventsTests(unittest.TestCase):
    def test_conditional_bonus_and_no_residual(self):
        players,rows,matches,proj=sample()
        players=players.iloc[:1]
        matches=pd.concat([matches.iloc[:1].assign(fixture_id=i) for i in range(1,5)],ignore_index=True)
        matches["away_goals"]=[1,1,0,0]
        rows=pd.DataFrame([dict(player_id=1,team_id=1,fixture_id=i,minutes=90,
            goals_scored=ar,assists=0,clean_sheets=cs,goals_conceded=0 if cs else 1,
            defensive_contribution=0,bonus=b,yellow_cards=int(i==1),red_cards=int(i==1),
            own_goals=0,penalties_saved=0,penalties_missed=0,
            total_points=100) for i,(ar,cs,b) in enumerate([(0,0,0),(1,0,2),(0,1,1),(1,1,3)],1)])
        rates=build_player_rates(players,rows,matches,settings=PlayerSettings(xg_weight=0,prior_matches=0))
        a=rates.iloc[0]
        self.assertEqual(a.scoring_model,"events")
        self.assertEqual([a.bonus_00,a.bonus_10,a.bonus_01,a.bonus_11],[0,2,1,3])
        r=effective_rates(rates,{("2030-31",1):{"other_per_app":20}},"2030-31")
        x=project_player_fixtures(r,proj.assign(xg=0,clean_sheet=0)).iloc[0]
        self.assertEqual(x.bonus_xp,0)
        self.assertEqual(x.other_xp,0)
        self.assertEqual(x.yellow_card_xp,0)
        self.assertAlmostEqual(x.red_card_xp,-.75)
        self.assertAlmostEqual(x.xp,x[COMPONENTS].sum())
        y=project_player_fixtures(r,proj.assign(xg=2,clean_sheet=1)).iloc[0]
        self.assertGreater(y.bonus_xp,x.bonus_xp)
        self.assertAlmostEqual(y.bonus_xp,1+2*y.attack_return_probability)
        self.assertEqual(y.earned_cs_probability,1)
        self.assertFalse(r.iloc[0].overridden)
        z=project_player_fixtures(effective_rates(rates,{("2030-31",1):{"excluded_gameweeks":(17,)}},"2030-31"),proj)
        self.assertTrue(z[COMPONENTS].eq(0).all().all())

    def test_forward_does_not_earn_cs_and_unknown_events(self):
        players,rows,matches,proj=sample()
        players=players.iloc[:1].assign(position=4)
        rates=build_player_rates(players,rows,matches)
        p=project_player_fixtures(effective_rates(rates,{},"2030-31"),proj)
        self.assertTrue(p.earned_cs_probability.eq(0).all())
        self.assertTrue(p.bonus_xp.eq(0).all())
        self.assertTrue(p.other_xp.eq(0).all())
        self.assertEqual(rates.attrs["event_coverage"]["bonus"],0)

    def test_penalty_save_opportunity_is_pooled(self):
        players,rows,matches,proj=sample()
        players=players.assign(position=1)
        rows=rows.iloc[:2].assign(minutes=90,goals_scored=0,assists=0,
            clean_sheets=[1,0],goals_conceded=[0,2],saves=[3,6],bonus=[0,0],
            yellow_cards=0,red_cards=0,own_goals=0,penalties_saved=[1,0],
            penalties_missed=0,total_points=[12,3])
        rows=pd.concat([rows,rows.assign(player_id=2,penalties_saved=0)],ignore_index=True)
        r=build_player_rates(players,rows,matches)
        self.assertAlmostEqual(r.iloc[0].event_penalties_saved,.25)
        self.assertAlmostEqual(r.iloc[1].event_penalties_saved,.25)

    def test_rare_event_and_save_fallback(self):
        players,rows,matches,proj=sample()
        players=players.iloc[:1].assign(position=1)
        rows=rows.iloc[:2].assign(minutes=90,goals_scored=0,assists=0,
            clean_sheets=[1,0],goals_conceded=[0,2],saves=[3,6],bonus=[2,0],
            yellow_cards=[0,1],red_cards=0,own_goals=0,penalties_saved=[1,0],
            penalties_missed=0,total_points=[14,2])
        h=scoring_history(players,rows,matches)
        self.assertTrue(h.actual_unexplained.eq(0).all())
        r=build_player_rates(players,rows,matches)
        x=project_player_fixtures(effective_rates(r,{},"2030-31"),proj).iloc[0]
        self.assertAlmostEqual(x.save_xp,1.5)
        self.assertAlmostEqual(x.penalty_save_xp,2.5)
        self.assertAlmostEqual(x.yellow_card_xp,-.5)
        self.assertAlmostEqual(x.bonus_xp,2*x.earned_cs_probability)
        self.assertEqual(x.other_xp,0)

if __name__=="__main__": unittest.main()
