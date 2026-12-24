"""Offline page smoke tests. Skipped by the lightweight data-only workflow."""
import importlib.util
import unittest
from pathlib import Path

@unittest.skipUnless(importlib.util.find_spec("streamlit") is not None,"Streamlit UI dependencies not installed")
class UISmoke(unittest.TestCase):
    def test_demo_pages(self):
        from streamlit.testing.v1 import AppTest
        app=Path(__file__).resolve().parents[1]/"app.py"
        a=AppTest.from_file(str(app),default_timeout=45).run()
        # Make the smoke test independent of whatever real datasets are present.
        next(x for x in a.selectbox if x.label=="Dataset").set_value("DEMO").run()
        def check():
            self.assertFalse(a.exception,[x.message for x in a.exception])
            self.assertFalse(a.error,[x.value for x in a.error])
        check()
        for page in ("Team ratings","Gameweek projections","Data explorer","Model lab","Player projections","Player model lab","Fixture explorer"):
            next(x for x in a.radio if x.label=="Navigate").set_value(page).run(timeout=45)
            check()
        next(x for x in a.selectbox if x.label=="Metric").set_value("Clean sheet odds").run()
        check()

if __name__=="__main__": unittest.main()
