FPL Projection Lab
A personal, team-first Fantasy Premier League analytics dashboard. The app is read-only with respect to the data repository. GitHub Actions collects and validates the data independently, so the dashboard does not need to be awake.
The multiplicative Poisson team forecast defaults to opponent-adjusted strengths with equal historical weights. A separate appearance-conditional player model forecasts FPL points, with adjustable historical production rates, availability indicators and rolling model evaluation. It does not forecast lineups or minutes.
Updating an existing deployment (player model v2)
If you already have the app working, do not recreate your repository or delete any files in data/. The update changes only the following repository files:
Repository path
Purpose
app.py
New lab navigation, previous-season lookup
fpl/player_points.py
Revised scoring, settings, availability, manual exclusions
fpl/player_lab.py
New player-model walk-forward lab
scripts/import_history.py
Archive roster and stable codes; safe duplicate handling
model_settings.json
Opponent-adjusted equal-weight default (retain your own if intentionally different)
player_model_settings.json
Independent committed player settings
tests/test_player_points.py
Player model tests
tests/test_player_lab.py
Rolling player model tests
tests/test_ui.py
UI smoke tests
README.md
Instructions
Replace or create the files at those exact paths on your deployed GitHub branch.
Run Actions → Refresh FPL data → Run workflow with historical_season = 2025-26, even if you imported it before. The old importer wrote an empty historical player roster; this one preserves permanent codes and positions for prior-season priors and the player lab. Leave full_backfill false. No existing live data or overrides need deleting.
Wait for the bot commit and reload/reboot the existing Streamlit app.
Open Player projections. The defaults are already applied. Under Player model settings you can adjust and export the independent player settings JSON. Under Player rate overrides, choose a player and enter specific rate overrides or manually exclude known unavailable gameweeks.
Open Player model lab, select 2025–26 and/or 2026–27, choose model variants and run the comparison. Use a shorter gameweek window for quick tests. A previous-season archive is used only if complete and older than the selected season; missing or unmatched player codes fall back to positional priors without blocking projections.
The existing scheduled workflows, dependencies and Community Cloud deployment do not need changing. The public FPL API refresh already retains current injury news, status and raw next-round chance. The player projection table reads those fields; it does not estimate a future availability probability.
Player model methodology
Defaults in player_model_settings.json: player expected-production weight 0.75, previous-season share of attacking prior 0.50, prior matches 5.0, GK matchup save weight 1.0. These are independent of team xG settings.
All player rates exclude zero-minute history. Attacking points are the position goal-point value times goals plus three times FPL assists. For expected production, xG receives the position goal-point value and xA receives three points times the historical position-specific FPL-assist/xA calibration factor. At each forecast cutoff, the factor is estimated only on eligible historical appearances. Rows without paired xG/xA and team xG revert to actual numerator and denominator.
The attacking rate is the ratio of blended actual/expected production to blended actual/expected full-team goals, with prior pseudo-exposure on each side. The prior uses current-season positional production/exposure per full-90 equivalent, optionally mixed 50/50 with the same player's previous-season production/exposure per full-90 equivalent (stable code, same FPL position and at least five appearances in the previous season). No historical role or minutes forecast is inferred by that prior. The fixture's forecast team goals multiply the rate. Other rates retain the original position-only prior and P60 is the observed historical 60+ fraction.
Keeper save points are the observed integer floor(saves/3) per match. The matchup rate is historical save points divided by full-team xGA in appearances, regularized by five positional appearance equivalents. Projected save points are the rate times fixture xGA, blended with the regularized historical save-points average. Baseline save points are removed from Other before the separate saves component is added. Old other_per_app overrides still mean the combined historical residual (including baseline keeper saves), so old override files remain valid. If keeper save data is incomplete, the combined historical Other component remains intact.
The projections are conditional on an appearance. Official current availability and recent appearances are ranking/context filters, not predictors of future participation. "Recent apps" is the count in the latest five completed fixtures for the player's current club (or fewer if the club has played fewer). A low sample means fewer than five current-season appearances. Last played is the most recent recorded appearance across clubs. The official next-round chance is displayed as supplied and never multiplied into projected points. Enable/disable "Hide currently unavailable players" as desired.
Manual gameweek exclusions apply zero points to every fixture in the selected week, including doubles; the unadjusted conditional projection remains visible. An excluded player is not replaced or autosubbed by the app. Export the override CSV and commit it at data/player_overrides.csv to retain edits across sessions. Old numeric-rate overrides remain compatible; the optional excluded_gameweeks column uses semicolon-separated numbers (e.g. 17;18).
The player lab evaluates only actual appearances with the minimum prior history. Models share the same team forecast and evaluation cohort. Prior history is restricted to fixtures completed before each batch; the latest quarter of evaluated gameweeks within each season is shown separately. The lab reports total-points RMSE, MAE, bias, MID/FWD goals+assist RMSE and GK total-points RMSE. It does not use today's injury status, manual exclusions or future match minutes to predict past matches. Results are descriptive; repeated selection on the same held-out set can overfit. No squad optimizer or availability model is added.
Quick start: GitHub + Streamlit Community Cloud
1. Upload the project to GitHub
Create an empty GitHub repository (private is recommended for personal use). For example, fpl-projection-lab. No initial README is necessary.
Extract the ZIP. Upload the contents of the extracted project directory to the repository root, not the ZIP itself or an extra enclosing folder.
Keep .github/workflows/, .streamlit/, fpl/, scripts/, tests/ and data/ intact. The dot-prefixed folders are essential and may be hidden by your file explorer. In the GitHub UI you can create the workflow files at their exact paths if drag-and-drop omits hidden directories.
Confirm app.py and requirements.txt are visible at the root on main.
If using Git from a folder containing these files:
git init
git branch -M main
git add .
git commit -m "Initial FPL Projection Lab"
git remote add origin https://github.com/YOUR_USERNAME/fpl-projection-lab.git
git push -u origin main
If you already cloned the repository, skip the init/remote steps. Do not overwrite existing Git history. Authentication is handled by GitHub/Git Credential Manager.
2. Enable and run GitHub Actions first
In the repository, open Settings → Actions → General. Make sure Actions is enabled and the organization/repository policy allows GitHub-hosted actions.
Under Workflow permissions, allow read and write permissions when your repository policy permits it. The supplied workflow declares permissions: contents: write and needs permission to push validated data. No personal access token, FPL credentials, or API key is required.
Open Actions → Refresh FPL data → Run workflow on the default branch. Leave full_backfill false for the first run (first run already backfills). Leave historical_season blank for now.
Wait for the job to finish. The initial backfill calls each listed player's match-history endpoint sequentially with a respectful delay; expect several minutes. If the job fails, inspect the log instead of manually inserting zero xG or publishing incomplete inputs.
Check that a bot commit created data/seasons/<season>/ and that metadata.json reports completed fixtures and player-match rows.
The workflow runs at 07:23 and 19:23 UTC daily and can also run manually. On days with no changed/completed fixtures, it fetches the two small list endpoints only and does not re-fetch every player. GitHub scheduling can be delayed; in inactive public repositories scheduled workflows may be disabled. A GitHub Actions log will explain data validation failures. If write permission is denied or a branch rule prevents the push, adjust the repository's approved bot/write policy or use a dedicated workflow-writable branch; don't put a personal access token in the source.
If the FPL API changes or restricts requests, the job fails without committing an incomplete season. The last published data remains visible. Start with the normal incremental run; use full_backfill=true to reconcile all completed fixtures after corrections, transfers, or a data schema change. Avoid repeated backfills if you hit rate limits.
3. Deploy to Streamlit Community Cloud
Go to share.streamlit.io, sign in, and connect your GitHub account. Authorize access to the new repository.
Click Create app, then choose the option for an existing app/repository.
Select your repository, branch main, and main file path app.py. Choose an available app subdomain.
Under advanced settings, select Python 3.12 if offered. No secrets are necessary for this version.
Click Deploy. It installs requirements.txt and opens the app.
Review the sidebar data source and timestamp. The default dataset should be the latest saved season; the yellow synthetic-demo warning must not appear if you're viewing real data.
A private repository's app is private by default; Community Cloud currently allows one private app at a time. Check App Settings → Sharing if you want to change access. Streamlit may sleep after inactivity; this does not stop the GitHub Actions refresh. On a new GitHub commit, Streamlit normally detects the changed repository. If the displayed timestamp is stale, reopen/reboot the app.
Official instructions:
Deploy a Streamlit app
Community Cloud app management
Sharing/private apps
GitHub Actions scheduled/manual triggers
Run locally (optional)
Use Python 3.12. In PyCharm, create a virtual environment and set the project root as the working directory. From a terminal:
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m scripts.refresh_data
python -m streamlit run app.py
Skip the refresh command to explore the explicitly labeled synthetic demo. The app itself never hits FPL endpoints while rendering.
Historical backtesting
The app can work with any season collected by the pipeline or a completed historical season imported from the community Vaastav archive. In the GitHub Actions Refresh FPL data manual run, enter 2025-26 in historical_season. This imports the archived 380-fixture season after the live refresh succeeds. You can repeat for other seasons with complete match-level xG data.
Local alternative:
python -m scripts.import_history --season 2025-26
# Or use your own downloaded archive files:
python -m scripts.import_history --season 2025-26 --local-dir PATH_TO_SEASON_FOLDER
Required archive layout: fixtures.csv, teams.csv, players_raw.csv, gws/merged_gw.csv. The player metadata preserves stable FPL codes and positions. Equivalent duplicate rows are collapsed; conflicting rows still fail validation. A historical season is never permitted to overwrite a season already collected from the live FPL API. The importer deliberately refuses incomplete or missing xG datasets; old seasons before xG became available will not work. The archive may not have older defensive contribution fields; they remain missing rather than being filled with zeros.
Pages
Fixture explorer: heatmap by team and GW, adjustable horizon, team goals, expected goals against, clean sheet probability, opponent ratings and baseline-relative matchup deltas. Forecast totals correctly include multiple fixtures; a blank GW displays a dash. Select a team & GW for individual match breakdowns and Poisson goal distributions.
Team ratings: attack and reciprocal concession strength plot, raw goal/xG rates, effective sample size, pre-GW rating history and match logs.
Gameweek projections: current or historical pre-deadline ranking, market comparisons, projected xG/xGA and CS odds. Historical forecasts are reconstructed, not claimed to be original archived forecasts.
Model lab: rolling pre-deadline validation, mean absolute goals error, Poisson deviance, Brier score, log loss, market RMSE and calibration charts. Compare 4 model variants. Explore a bounded 27-combination grid with the latest 25% of eligible gameweeks untouched during selection. The grid tunes xG weight, venue adjustment and recency; opponent adjustment and regularization are selected separately.
Player projections: multi-gameweek appearance-conditional player points, availability/status, recent appearances, prior sample sizes, scoring components, player-rate overrides and known-absence exclusions.
Player model lab: walk-forward backtests on actual appearances, common evaluation cohorts, original/revised/custom models, position-level results and chronological held-out comparisons.
Data explorer: sources, refresh time, match and player data, existing odds, player-match histories and archived next-round forecasts. CSV exports.
Persisting settings
All sidebar settings are interactive and apply across pages. The shipped model_settings.json has the calibrated workbook xG/venue values, opponent adjustment enabled and recency disabled. After exploring the model lab, you can Apply selected settings and then use the sidebar's Export model settings button. Replace model_settings.json in your GitHub repository with that download. The new app sessions and scheduled prospective forecast snapshots will use the committed settings. Editing sliders alone does not save them permanently or change the GitHub Action.
Do not automatically promote a parameter set just because it wins a small historical test. The workbook weights were calibrated against 60 bookmaker probabilities with updated statistics; they are starting values, not a prospective validation result. Keep testing with additional historical and future gameweeks.
Bookmaker odds
The user-supplied 60 prices from 2026/27 GW15–17 are included as margin-adjusted probabilities in data/bookmaker_odds.csv.
season,gameweek,team_code,fixture_id,probability,source
2026-27,17,ARS,,0.41,User supplied margin-adjusted odds
For single-fixture gameweeks, fixture_id can be empty. If a team plays twice in a GW, add one row per fixture ID; ambiguous team/GW-only odds are not matched. Odds input is optional. Use the Data Explorer upload for a session-only alternative; download and commit the desired complete CSV to persist it. Do not enter percentages as 41; use 0.41. The app does not scrape betting sites or make wagers.
Model math and assumptions
Let w be the xG weight. Blend each match's actual goals with xG:
observed_attack = w*xG + (1-w)*G
L_blend = mean of all blended scoring observations (both sides)
L_G = actual goals per team per match
lambda_home = (L_G + h) * home_attack * away_concession
lambda_away = (L_G - h) * away_attack * home_concession
P(clean sheet) = exp(-opponent_lambda)
The optional unadjusted workbook model uses the blended team scoring/concession means relative to the league blended baseline; goal rate multiplier is exactly 1. The default xG weight is 0.89230114 and venue adjustment is +/-0.13441854 goals. The actual league goal baseline and blended strength baseline are calculated from the data available at the forecast time. There is no fitted global scoring multiplier.
When recency is enabled, each fixture has a weight of 2^(-mean_of_both_teams'_match_ages/half_life). This gives both sides of a match a consistent weight and does not let dated scheduling bias one observation relative to the reverse. Actual and blended league baselines remain unweighted, as intended for the team-strength component.
Opponent adjustment estimates all attack and concession strengths jointly against blended match-level scoring observations using a weighted Poisson quasi-likelihood, with regularization toward 1.00. Each set of 20 relative strengths has arithmetic mean 1. The fitting venue offset is the blended baseline times (L_G +/- h)/L_G, keeping the same relative home/away effect. The regularization slider approximates prior matches as a log-strength ridge penalty; it is not an empirical sample count. The final scoring equation uses the actual-goals baseline, not the blended rate. Goals and xG are not assumed to be independent Poisson observations; the loss is used as a mean-fitting criterion for the fractional blend.
In extremely sparse samples venue h is capped at 95% of L_G to preserve positive predictions. Forecasts are independent marginal Poisson rates; the goal distribution is conditional on the model, not a full player simulation. For a DGW, expected clean sheets = sum of per-match probabilities, not the probability that the team keeps any clean sheet.
Validation
Rolling reconstruction trains only on prior completed match observations before the game's known FPL deadline (or kickoff minus 90 minutes when an historical archive lacks deadlines). Kickoff plus 3 hours is used as a conservative match-finish proxy. Evaluation uses finalized completed rounds, excluding partially finalized rounds. A minimum 50 training fixtures is required. Each historical season is fitted independently without incorporating later results or automatically assuming unchanged prior-year club strengths. For multi-season tuning, selection/holdout are split by chronological forecast batch, not individual match row.
The 27-candidate search uses xG weights 0.65, 0.89230114 and 1.00, venue adjustments 0.08, 0.13441854 and 0.20, and half-lives off, 10 and 20 matches. It selects by either actual-goal Poisson deviance or clean-sheet Brier score, not directly by the three available market weeks. No parameter is automatically persisted. The search is intentionally modest to limit overfitting and computation on Community Cloud.
Reconstructing old games from current corrected stats is not exactly what was available at the time (late provider corrections, changed deadlines and schedule rescheduling are possible). For prospective checks the refresh job stores the latest projection for the next deadline, before that deadline, under data/snapshots/<season>/GWxx.parquet. The committed model settings and generation timestamp are included. The job never writes a snapshot after the relevant deadline. GitHub history also preserves earlier snapshots.
Data engineering
The app uses Fantasy Premier League's publicly accessible, unofficially documented JSON endpoints:
https://fantasy.premierleague.com/api/bootstrap-static/
https://fantasy.premierleague.com/api/fixtures/
https://fantasy.premierleague.com/api/element-summary/{player_id}/
Official fixture scores supply actual goals. Team xG is the sum of each side's players' FPL match xG. Opponent xG is xGA. This is an estimate of the provider's team aggregate (individual rounding, scoring-definition differences and coverage can matter); check a few fixtures against your existing provider. It is not guaranteed identical to Opta/FotMob/Understat/Sportmonks team xG.
Initial refresh gathers all listed players' histories; incremental runs use fixture score/completion/data-checked changes and re-fetch the impacted clubs and previously known participants. All requests are sequential, throttled and retried only on transient errors. These endpoints are unofficial; availability, schema and rate limits may change. Refreshes are aborted if necessary match fields are absent, player coverage is implausible, xG is missing or duplicate records exist. Goal tally mismatches are reported as warnings because official fixture scores remain authoritative. Reconcile with a full backfill periodically if necessary. An update from a provider without any fixture/status signature change is not discovered on a normal incremental run.
Canonical storage is partitioned by season:
teams.parquet: season team IDs and abbreviations.
fixtures.parquet: unique fixture ID, gameweek, kickoff, FPL deadline, home/away teams, official score and finalized state.
players.parquet: latest player metadata plus raw payload.
player_matches.parquet: unique (season, fixture ID, player ID), historical team/opponent/venue, minutes, xG/xA, goal stats, saves, bonus, defensive contributions and other retained raw match statistics.
matches.parquet: one row per completed fixture with actual goals and xG.
metadata.json: refresh source, time, counts and quality warnings.
Past club attribution uses the player's historical fixture and venue, not current membership from bootstrap. This matters when a player transfers clubs. Fixture identity, not just gameweek, also supports blanks and doubles. Players are projected using their historical appearance-level points components and the team forecast, with current club membership used only for upcoming fixtures. Historical evaluation uses the club represented in each past fixture.
Historical source: Vaastav/Fantasy-Premier-League. The archive and original endpoints may be subject to their provider's terms; this project is for private/personal use and does not redistribute publicly scraped source data in this ZIP. The supplied demo is entirely synthetic.
Project tree
app.py
model_settings.json
player_model_settings.json
requirements.txt
requirements-data.txt
README.md
.streamlit/config.toml
.github/workflows/refresh-data.yml
.github/workflows/tests.yml
fpl/__init__.py
fpl/data.py
fpl/model.py
fpl/player_points.py
fpl/player_lab.py
scripts/__init__.py
scripts/refresh_data.py
scripts/import_history.py
tests/test_model.py
tests/test_data.py
tests/test_player_points.py
tests/test_player_lab.py
tests/test_ui.py
data/bookmaker_odds.csv
Troubleshooting
Synthetic demo warning: populate the live data with the workflow and wait for the bot commit before using the app for FPL decisions.
Actions 403 or push failed: check workflow write permission and branch rules; rerun on the default branch after resolving them.
FPL upstream 403/429/timeouts: don't circumvent rate limits; retry later or use a verified alternative source. No new invalid dataset should be committed. If persistent, share the workflow log for adapter debugging.
Incomplete player coverage: inspect the named fixture/team in the Action log, compare provider stats and retry a full backfill once data settles. It is preferable to retain the last good dataset rather than fabricate missing xG. A red card/missing historical player can need a reviewed validator adjustment.
Historical archive missing xG or incomplete season: select a more recent complete archive or supply a compatible local archive.
Bookmaker odds blank: check season, team code, gameweek and fixture ID. Market RMSE appears only when probabilities match.
No historical predictions: each forecast needs 50 prior matches.
Slow model lab: reduce number of seasons or evaluated GWs. Model fitting is cached; 27 candidates across many seasons can take time on free hosting.
Tests and deployment status
The package includes deterministic model and mock-API integration tests. The Streamlit UI was also smoke-tested using the synthetic demo data. No personal FPL account, live FPL credentials or paid services are required. The real current-season API download and GitHub/Community Cloud deployment must be verified when the workflow is run from your repository. No live dataset is bundled; it is populated by the first successful refresh.