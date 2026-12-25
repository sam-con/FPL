"""Verify squad legality, exact objective, availability, and fixture aggregation."""
import itertools
import unittest
import numpy as np
import pandas as pd
from fpl.squad_optimizer import (optimize_squad,prepare_pool,remaining_fixtures,
                                POSITIONS,MIN_START,MAX_START)

def small_pool(gws=(17,18,19)):
    # Small enough for brute force; distinct cheap/expensive options by position,
    # different fixture strengths, club cap and a real blank/double.
    rng=np.random.default_rng(314)
    rows=[]
    for pos,count in [("GK",3),("DEF",6),("MID",6),("FWD",4)]:
        for j in range(count):
            i=len(rows)+1
            rows.append(dict(player_id=i,player=f"P{i}",pos=pos,team_code=f"T{(j+len(rows))%7}",
                             price=float(rng.integers(40,67))/10,
                             **{f"GW{w}":float(rng.uniform(-1.,8.)) for w in gws}))
    p=pd.DataFrame(rows)
    p.loc[0,"GW17"]=0.;p.loc[1,"GW18"]=11.
    return p

def independent_brute(p,gws,budget,required_ids=(),excluded_ids=()):
    """No solver and no optimizer helpers: enumerate squads and every XI."""
    pos=[list(p.index[p.pos.eq(k)]) for k in POSITIONS]
    best=-np.inf
    # Every enumerated squad is ordered GK/DEF/MID/FWD, so its valid
    # eleven-player index patterns are identical. Precompute only once.
    pp=np.repeat(list(POSITIONS),list(POSITIONS.values()))
    legal=np.array([eleven for eleven in itertools.combinations(range(15),11)
                    if all(MIN_START[k]<=np.sum(pp[list(eleven)]==k)<=MAX_START[k] for k in POSITIONS)])
    for combos in itertools.product(*(list(itertools.combinations(q,POSITIONS[k])) for k,q in zip(POSITIONS,pos))):
        idx=sum((tuple(x) for x in combos),())
        ids=set(p.loc[list(idx),"player_id"])
        if not set(required_ids)<=ids or ids&set(excluded_ids): continue
        if round(p.loc[list(idx),"price"].sum()*10)>round(budget*10): continue
        clubs=p.loc[list(idx),"team_code"]
        if clubs.value_counts().max()>3: continue
        # Remove four players from the squad; retain legal formation.
        ix=np.array(idx)
        arr=p.loc[ix,[f"GW{g}" for g in gws]].to_numpy()
        selected=arr[legal]
        v=float((selected.sum(axis=1)+selected.max(axis=1)).max(axis=0).sum())
        best=max(best,v)
    return best

class SquadOptimizerTests(unittest.TestCase):
    def test_exact_against_bruteforce(self):
        p=small_pool();gws=[17,18,19]
        r=optimize_squad(p,gws,81.0,time_limit=10)
        brute=independent_brute(p,gws,81.0)
        self.assertAlmostEqual(r.total_xp,brute,places=7)
        self.assertEqual(r.squad.pos.value_counts().to_dict(),POSITIONS)
        self.assertLessEqual(r.cost,81.+1e-9)
        self.assertLessEqual(r.squad.team_code.value_counts().max(),3)
        for _,q in r.lineups.groupby("gameweek"):
            self.assertEqual(q.starter.sum(),11)
            self.assertEqual(q.captain.sum(),1)
            self.assertEqual(q.vice.sum(),1)
            self.assertEqual(q.player_id.nunique(),15)
            self.assertTrue(q.loc[q.captain,"starter"].all())
            self.assertEqual(q.loc[q.starter,"pos"].value_counts()["GK"],1)
            self.assertGreaterEqual(q.loc[q.starter,"pos"].value_counts()["DEF"],3)
            self.assertAlmostEqual(q.loc[q.starter,"xp"].max(),q.loc[q.captain,"xp"].iloc[0])
            self.assertAlmostEqual(q.counted_xp.sum(),q.loc[q.starter,"xp"].sum()+q.loc[q.captain,"xp"].sum())
        self.assertAlmostEqual(r.squad.counted_xp.sum(),r.total_xp)
        self.assertAlmostEqual(r.weekly.total_xp.sum(),r.total_xp)
        self.assertGreaterEqual(r.upper_bound+1e-8,r.total_xp)
    def test_no_feasible_squad(self):
        p=small_pool()
        with self.assertRaisesRegex(ValueError,"No legal squad"):
            optimize_squad(p,[17,18,19],20,time_limit=5)
        with self.assertRaisesRegex(ValueError,"Not enough eligible GK"):
            optimize_squad(p[p.pos.ne("GK")],[17],100,time_limit=5)
    def test_constrained_exact_against_bruteforce(self):
        p=small_pool();gws=[17,18,19]
        # A required GK is never worth starting; even the secondary bench
        # optimization must preserve him.
        p.loc[p.player_id.eq(1),["GW17","GW18","GW19"]]=-20.
        p.loc[p.player_id.eq(2),["GW17","GW18","GW19"]]=20.
        required={1,4};excluded={9,19}
        r=optimize_squad(p,gws,85.,required_ids=required,excluded_ids=excluded)
        self.assertAlmostEqual(r.total_xp,independent_brute(p,gws,85.,required,excluded),places=7)
        self.assertTrue(required<=set(r.squad.player_id))
        self.assertFalse(excluded&set(r.squad.player_id))
        self.assertEqual(r.squad.loc[r.squad.player_id.eq(1),"starts"].iloc[0],0)
        self.assertEqual(r.candidate_count,len(p)-len(excluded))
        self.assertLessEqual(r.cost,85.)
        self.assertLessEqual(r.squad.team_code.value_counts().max(),3)
    def test_invalid_player_constraints(self):
        p=small_pool()
        with self.assertRaisesRegex(ValueError,"both required and excluded"):
            optimize_squad(p,[17],100,required_ids=[1],excluded_ids=[1])
        with self.assertRaisesRegex(ValueError,"Required players lack"):
            optimize_squad(p,[17],100,required_ids=[999])
        with self.assertRaisesRegex(ValueError,"Too many required GK"):
            optimize_squad(p,[17],100,required_ids=[1,2,3])
        p.loc[p.player_id.isin([1,4,10,16]),"team_code"]="AAA"
        with self.assertRaisesRegex(ValueError,"one club"):
            optimize_squad(p,[17],100,required_ids=[1,4,10,16])
        with self.assertRaisesRegex(ValueError,"alone exceed"):
            optimize_squad(p,[17],1,required_ids=[1])
        with self.assertRaisesRegex(ValueError,"Not enough eligible GK"):
            optimize_squad(p,[17],100,excluded_ids=[1,2])
        with self.assertRaisesRegex(ValueError,"No legal squad"):
            optimize_squad(p,[17],20,required_ids=[1])
    def test_blanks_doubles_missing_and_filters(self):
        rates=pd.DataFrame([
            dict(player_id=i,player=f"P{i}",pos="MID",team_id=team,price=5.,
                 appearances=8,recent_apps=recent,unavailable=out,status=status,
                 chance_next=chance)
            for i,team,recent,out,status,chance in [(1,1,5,False,"a",100),(2,1,4,False,"a",100),
                 (3,2,5,False,"a",100),(4,1,2,False,"a",100),
                 (5,2,5,True,"i",0),(6,2,5,False,"d",75)]
        ])
        teams=pd.DataFrame({"team_id":[1,2],"team_code":["A","B"]})
        rows=[]
        for row in rates.itertuples():
            # Team 1 has two fixtures in 17 and a blank in 18.
            # 2 is missing one fixture projection; 3 has manual zero.
            fixtures=[(17,11,2.),(17,12,3.)] if row.team_id==1 else [(18,13,3.)]
            for gw,fid,xp in fixtures:
                if row.player_id==2 and fid==12: xp=np.nan
                if row.player_id==3: xp=0.
                rows.append(dict(player_id=row.player_id,team_id=row.team_id,gameweek=gw,fixture_id=fid,xp=xp))
        f=pd.DataFrame(rows)
        pool=prepare_pool(rates,f,teams,[17,18,19],exclude_doubtful=True)
        self.assertEqual(set(pool.player_id),{1,3})
        p=pool.set_index("player_id")
        self.assertEqual(p.loc[1,"GW17"],5.)
        self.assertEqual(p.loc[1,"GW18"],0.)
        self.assertEqual(p.loc[3,"GW18"],0.)
        self.assertTrue(p.GW19.eq(0).all())
        any_status=prepare_pool(rates,f,teams,[17,18],min_recent=0,hide_unavailable=False)
        self.assertEqual(set(any_status.player_id),{1,3,4,5,6})
        # Required players bypass appearance and availability screens, while
        # unknown projection rows are still rejected, even if required.
        forced=prepare_pool(rates,f,teams,[17,18],exclude_doubtful=True,required_ids=[2,4,5,6])
        self.assertEqual(set(forced.player_id),{1,3,4,5,6})
        self.assertNotIn(2,set(forced.player_id))
    def test_nonplaying_gk_accepted_but_cannot_start(self):
        rates=pd.DataFrame([
            dict(player_id=i,player=f"P{i}",pos=pos,team_id=1,price=price,
                 appearances=apps,recent_apps=apps,unavailable=False,status="a",chance_next=100)
            for i,pos,price,apps in [(1,"GK",5.,5),(2,"GK",3.9,0),(3,"MID",4.,0),(4,"GK",4.2,2)]])
        f=pd.DataFrame([dict(player_id=i,team_id=1,gameweek=17,fixture_id=1,xp=xp)
                        for i,xp in [(1,4.),(2,np.nan),(3,np.nan),(4,8.)]])
        teams=pd.DataFrame({"team_id":[1],"team_code":["A"]})
        pool=prepare_pool(rates,f,teams,[17]).set_index("player_id")
        self.assertEqual(set(pool.index),{1,2,4})
        self.assertFalse(pool.loc[1,"reserve_only"])
        self.assertTrue(pool.loc[[2,4],"reserve_only"].all())
        self.assertTrue(pool.loc[[2,4],"GW17"].eq(0).all())
    def test_keeper_strategies_and_constraints(self):
        p=small_pool()
        p["reserve_only"]=p.player_id.eq(2)
        p.loc[:2,"price"]=[5.,3.9,5.5]
        p.loc[:2,["GW17","GW18","GW19"]]=[[8.,1.,8.],[100.,100.,100.],[1.,8.,1.]]
        gws=[17,18,19]
        def gks(r): return set(r.squad.loc[r.squad.pos.eq("GK"),"player_id"])
        auto=optimize_squad(p,gws,100,keeper_strategy="auto")
        two=optimize_squad(p,gws,100,keeper_strategy="two")
        one=optimize_squad(p,gws,100,keeper_strategy="one")
        self.assertEqual(gks(auto),{1,3})
        self.assertEqual(gks(two),{1,3})
        self.assertAlmostEqual(auto.total_xp,two.total_xp)
        self.assertEqual(gks(one),{1,2})
        self.assertGreater(two.total_xp,one.total_xp)
        backup=one.lineups.loc[one.lineups.player_id.eq(2)]
        self.assertTrue(backup.reserve_only.all())
        self.assertTrue(backup.xp.eq(0).all())
        self.assertFalse(backup.starter.any())
        self.assertFalse(backup.captain.any())
        forced=optimize_squad(p,gws,100,required_ids=[2])
        self.assertIn(2,gks(forced))
        with self.assertRaisesRegex(ValueError,"Not enough starting-eligible"):
            optimize_squad(p.assign(reserve_only=p.pos.eq("GK")),gws,100)
        with self.assertRaisesRegex(ValueError,"No legal squad"):
            optimize_squad(p,gws,100,keeper_strategy="two",required_ids=[2])

    def test_locked_gameweek_excluded(self):
        fx=pd.DataFrame({"gameweek":[17,17,18,19],
             "kickoff_time":["2026-12-26T12:30Z","2026-12-27T17:00Z","2026-12-30T19:00Z","2027-01-03T15:00Z"],
             "deadline_time":["2026-12-26T11:00Z","2026-12-26T11:00Z",None,None],
             "finished":[True,False,False,False]})
        self.assertEqual(remaining_fixtures(fx,now="2026-12-27T10:00Z").gameweek.tolist(),[18,19])

if __name__=="__main__": unittest.main()
