"""Experiment configuration shared by the T255 analysis run and its plotting script.

``run_02_t255_veros_ar_sensitivity.py`` (GPU analysis) and ``plot_02_t255.py`` (figures
from ``results.npz``) both import this module, so the days, boxes and cost functions
are defined once. NumPy only: importing it pulls in no JAX or model code.

Days are numbered from 1: day 1 is START, 00-24 UTC. Step ``k`` is the coupled step
from ``k * COUPLING_HOURS`` to ``(k + 1) * COUPLING_HOURS`` hours after START.

``results.npz`` layout (written by the run, read by the plotting script):

* ``config``: :func:`config_json` at run time; the plotting script refuses a mismatch.
* Grids and masks: ``lon_atm``, ``lat_atm``, ``lon_ocn``, ``lat_ocn``, ``ocean_mask``
  (lon_ocn x lat_ocn), ``land_fraction`` (lon_atm x lat_atm), ``layer_depth``
  (upper DEPTH_MAX only, m).
* Forecast: ``jcm_daily_<field>`` (DAYS, ...), ``era5_daily_<field>`` (DAYS, lon_atm, lat_atm),
  ``hourly_<integrand>`` (N_STEPS,), animation ``frames_hours``, ``frames_precipitation``,
  ``frames_ivt`` (frame, lon, lat) on ``frames_lon``, ``frames_lat``.
* Per cost ``<cost>__<key>``: ``J``, ``J_sweep``, ``weights``, ``lead_steps``, ``sst``, ``sss``,
  ``surface_pressure`` (lead step, lon, lat), ``temperature_upper_<k>``, ``salinity_upper_<k>``,
  ``perturbation_<quantity>``.
"""

import json
import os
import pathlib

import numpy as np

START = "2022-12-21"                 # 00 UTC = start of day 1 (user, 2026-10-14)
DAYS = 12                            # days 1-12 (user, 2026-10-15)
WINDOW = (6, 9)                      # window costs: mean over days 6-9 inclusive (user, 2026-10-15)
SINGLE_DAYS = (6, 10, 12)           # single-day costs: days 6, 10 and 12 (user, 2026-10-15)
# Multi-case AR suite: the cost window is the 48 h of days 9-10, the start set so the ranked 48-h peak falls
# there (user, 2026-10-21). The single 2022-12-21 case keeps WINDOW, so its saved results still match.
AR_WINDOW = (9, 10)
AR_DAYS = 10                         # suite forecast length: days 1-10 (user, 2026-10-21)
AR_SINGLE_DAYS = (8, 10)             # suite single-day costs (user, 2026-10-21; day 6 dropped 2026-10-27)
COUPLING_HOURS = 1                   # the atmosphere and ocean exchange fluxes and SST every hour (notebook cell 2)
ATMOSPHERE_DT_MINUTES = 6            # Eulerian spectral T255: stable at 6 min (notebook cell 2)
BOX = dict(lat=(30.0, 50.0), lon=(220.0, 235.0))        # ocean box, degrees east (notebook cell 2)
LAND_BOX = dict(lat=(35.0, 50.0), lon=(235.0, 245.0))   # US West Coast land box (user, 2026-10-14)
# The AR suite's directory (cases, ranking, results), relative to each model's directory: the peak-centred suite
# (rank_ar_peaks_era5.py, run_ar_peak.py; TODO.md items 1-2). The fixed-box 3- and 6-degree suites were removed on
# 2026-11-05 (user); T255_AR_SUITE selects another directory.
AR_SUITE = os.environ.get("T255_AR_SUITE") or "output/ar_cases_peak"
COAST_BOX_LABEL = "west coast ocean box"   # upper-ocean box label of the case's own ocean box
# Upper-ocean boxes (user, 2026-10-15): the depth profiles sum |dJ/dT| and |dJ/dS| over the ocean cells of each.
UPPER_OCEAN_BOXES = {
    "north of Hawaii": dict(lat=(25.0, 40.0), lon=(195.0, 210.0)),      # 25-40N, 165W-150W
    "western Pacific": dict(lat=(10.0, 30.0), lon=(135.0, 150.0)),      # 10-30N, 135E-150E
    COAST_BOX_LABEL: BOX,                                               # the cost's ocean box (user, 2026-10-27)
}
# Impact regions of the AR suites: a land box and the nearshore-ocean box west of it, degrees east. The peak suites
# use the latitude bands to classify each AR's peak (ar_landfall.region_of; TODO.md item 2).
# Abutting ~6-degree latitude bands (user, 2026-10-27): about one AR width at the coast (ERA5 days 9-10 of the 15
# 3-degree suite cases: median 6.3 deg across the AR) and one coastal |IVT| decorrelation length (SamudrACE free run,
# job 34659741: 5-7 deg); analysis of 2026-10-27, LESSONS_LEARNED.md "6-degree boxes". SoCal is 5 deg: the coast
# leaves the US at 32.5N. Ocean-box longitudes as the 3-degree suite (plan of 2026-10-21); land boxes start
# west of the T255 coastline (easternmost ocean cell: 235.3E at 42-43N, 237.2E at 37N), so each holds its coast.
AR_REGIONS = {
    "pnw": dict(land=dict(lat=(43.0, 49.0), lon=(236.0, 241.0)),         # 43-49N, 124-119W
                ocean=dict(lat=(43.0, 49.0), lon=(228.0, 236.0))),       # 43-49N, 132-124W
    "norcal": dict(land=dict(lat=(37.0, 43.0), lon=(235.5, 240.0)),      # 37-43N, 124.5-120W
                   ocean=dict(lat=(37.0, 43.0), lon=(229.0, 237.0))),    # 37-43N, 131-123W
    "socal": dict(land=dict(lat=(32.0, 37.0), lon=(238.0, 243.5)),       # 32-37N, 122-116.5W
                  ocean=dict(lat=(32.0, 37.0), lon=(232.0, 240.0))),     # 32-37N, 128-120W
}
# One colour per region in every figure, per-case and comparison (user, 2026-10-21): Okabe-Ito colour-blind-safe
# palette (Okabe & Ito 2008, "Color Universal Design"), blue / bluish green / vermillion, north to south.
REGION_COLORS = {"pnw": "#0072B2", "norcal": "#009E73", "socal": "#D55E00"}
REGION_TITLES = {"pnw": "Pacific Northwest", "norcal": "Northern California", "socal": "Southern California"}
# The gradient test (+0.5 K in the upper 100 m) perturbs each upper-ocean box in turn (user, 2026-10-27; before:
# north of Hawaii only). Saved as <cost>__perturbation__<perturbation_key(label)>__<quantity>.


def perturbation_key(label):
    """'north of Hawaii' -> 'north_of_Hawaii': an upper-ocean box label as a results.npz key part."""
    return label.replace(" ", "_")


DEPTH_MAX = 200.0                    # m; only the upper 200 m of the ocean is analysed (user, 2026-10-14)
# Lead times (h) of the mapped states, counted back from the end of a cost's first day, keyed by that day
# (user, 2026-10-21): 12 h, 1 day, then 4/8/12 days for day 12 and 2/4/6 days for day 6 and the days 6-9
# window. The 12-day and 6-day leads are the initial state. Day-10 costs are not mapped.
MAP_LEAD_HOURS = {12: (12, 24, 96, 192, 288), 6: (12, 24, 48, 96, 144)}

# Experiment variants for one model (T255_EXPERIMENT; unset: the shared experiment). Their settings follow the case.
EXPERIMENT = os.environ.get("T255_EXPERIMENT") or None
# "ar_core" (AR-centric suite, plan 2026-11-20, stage 4): the ERA5 candidates of ../output/era5_candidates, whose start
# is already 144 h before the ERA5 peak, run for AR_DAYS as the stage-3 screen (screen_forecast.py) did, with the cost
# ivt_ar_excess (ar_core_cost.py); no START/DAYS override, so the forecast is the screen's trajectory.
EXPERIMENT_CHOICES = ("samudrace_20day", "lead120", "lead144", "ar_core")
if EXPERIMENT and EXPERIMENT not in EXPERIMENT_CHOICES:
    raise ValueError(f"T255_EXPERIMENT={EXPERIMENT!r}; choose from {EXPERIMENT_CHOICES}")
# Multi-case AR suite: T255_CASE=<id> from AR_SUITE/ar_cases.json switches the start, days, costs and region boxes to
# that case. The JCM-Veros suite's starts come from ERA5 (rank_ar_peaks_era5.py); with T255_EXPERIMENT=samudrace_20day,
# from SamudrACE's own free run (../samudrace/AR_SUITE/ar_cases.json, scripts/select_ar_peaks_samudrace.py).
# Unset: the single 2022-12-21 case above.
CASE = os.environ.get("T255_CASE") or None
if CASE:
    _suite = pathlib.Path(__file__).parent / ("../samudrace" if EXPERIMENT == "samudrace_20day" else ".") / AR_SUITE
    _cases = json.loads((_suite / "ar_cases.json").read_text())["cases"]
    _case = {c["id"]: c for c in _cases}.get(CASE)
    if _case is None:
        raise ValueError(f"T255_CASE={CASE!r} is not in {_suite / 'ar_cases.json'}")
    REGION = _case["region"]
    START, DAYS, WINDOW, SINGLE_DAYS = _case["start"], AR_DAYS, AR_WINDOW, AR_SINGLE_DAYS
    # SAFARI-AR suites (region "npac", era5_candidates/select_candidates.py) have no coastal boxes: keep the defaults,
    # which only the SAFARI-DA box costs use. Their start is already 144 h before the ERA5 peak, and AR_DAYS = 10 is
    # the screen length (era5_candidates/common.py: SCREEN_H).
    if REGION in AR_REGIONS:
        BOX, LAND_BOX = AR_REGIONS[REGION]["ocean"], AR_REGIONS[REGION]["land"]
        UPPER_OCEAN_BOXES = {**UPPER_OCEAN_BOXES, COAST_BOX_LABEL: BOX}
    # Every suite cost: 1, 2, 3, 5 and 10 days before the end of its LAST day, as the SamudrACE 20-day variant, so
    # the two line up column by column (user, 2026-10-27); the 10-day lead is the initial state, and for day-8 costs
    # the initial state (8 days) replaces it. MAP_LEAD_FROM_LAST_DAY is set below.
    MAP_LEAD_HOURS = {d: tuple(h for h in (24, 48, 72, 120, 240) if h < 24 * d) + (min(240, 24 * d),)
                      for d in sorted({WINDOW[1], *SINGLE_DAYS})}
else:
    REGION = None
# Leads of the mapped states are counted back from the end of a cost's FIRST day, except in the AR suite and the
# experiment variants, which set MAP_LEAD_FROM_LAST_DAY (lead_day).
MAP_LEAD_FROM_LAST_DAY = bool(CASE)
MOVIE_COST = "ivt_ocean_day10"
# "samudrace_20day" (user, 2026-10-23): SamudrACE over 20 days with the AR picked from its free run so the cost
#   window is days 19-20 (48 h, as the AR suite); single days 18 and 20 (user, 2026-10-27); maps at the AR suite's
#   leads of 1, 2, 3, 5 and 10 days plus 15 days and the initial state (user, 2026-10-27), before the end of each
#   cost's last day -- for a day-20 cost, 5-20 days are SamudrACE's ocean states.
if EXPERIMENT == "samudrace_20day":
    DAYS, WINDOW, SINGLE_DAYS = 20, (19, 20), (18, 20)
    MAP_LEAD_FROM_LAST_DAY = True
    MAP_LEAD_HOURS = {d: (24, 48, 72, 120, 240, 360, 24 * d) for d in (18, 20)}   # keyed by lead_day
    MOVIE_COST = "ivt_ocean_day20"
# "lead120" (user, 2026-11-10; forecast_compare.py): SPEEDY vs ECHAM forecasts of a suite case started from ERA5
#   exactly LEAD120_HOURS before the case's ERA5 peak (ar_cases.json era5_peak_hour, rank_ar_peaks_era5.py), so START
#   carries an hour ("YYYY-MM-DDTHH:MM"; ERA5 is 6-hourly). DAYS covers the peak and its +HALF_WINDOW_H (12 h,
#   ar_landfall) in whole days, the coupled run's unit. The ocean starts from GLORYS at 00 UTC of START's date
#   (user, 2026-11-10: "exactly 120 h before"; GLORYS is daily), so up to 18 h before the atmosphere.
LEAD120_HOURS = 120
if EXPERIMENT == "lead120":
    if not CASE:
        raise ValueError("T255_EXPERIMENT=lead120 needs T255_CASE")
    _peak = np.datetime64(_case["start"]) + np.timedelta64(int(_case["era5_peak_hour"]), "h")
    START = np.datetime_as_string(_peak - np.timedelta64(LEAD120_HOURS, "h"), unit="m")   # YYYY-MM-DDTHH:MM
    DAYS = -(-(LEAD120_HOURS + 12) // 24)   # ceil((120 + 12) / 24) = 6
# "lead144" (user, 2026-11-16; run_ar_peak.py, fpv_gradient/perturb/echam.py): the peak suite restarted from ERA5
#   LEAD144_HOURS before each case's ERA5 peak ("6 day start offset"), so the storm stays near ERA5's and the adjoint
#   is used at leads <= 5 days (the 7-day adjoint is not valid). A model's peak is sought within PEAK_SHIFT_H of
#   ERA5's, as forecast_verify.PEAK_SEARCH_H does: in the 22 lead120 forecasts the peaks came 18 h early to 18 h
#   (SPEEDY) and 24 h (ECHAM) late (output/forecast_compare/peaks.csv). DAYS covers the latest accepted peak and its
#   +12 h (ar_landfall.HALF_WINDOW_H). Without T255_CASE the experiment only names the suite (the batch scripts
#   look the case up under it), so no error.
LEAD144_HOURS = 144
PEAK_SHIFT_H = 24
if EXPERIMENT == "lead144" and CASE:
    _peak = np.datetime64(_case["start"]) + np.timedelta64(int(_case["era5_peak_hour"]), "h")
    START = np.datetime_as_string(_peak - np.timedelta64(LEAD144_HOURS, "h"), unit="m")   # YYYY-MM-DDTHH:MM
    DAYS = -(-(LEAD144_HOURS + PEAK_SHIFT_H + 12) // 24)   # ceil((144 + 24 + 12) / 24) = 8
# The sensitivity movies (plot_02_t255.movie, user 2026-10-21): one cost, SST/p_s every MOVIE_HOURS, upper-ocean T/S
# every MOVIE_UPPER_HOURS. A suite run keeps the upper-ocean T/S of MOVIE_COST (set above) every MOVIE_HOURS
# (user, 2026-10-22).
MOVIE_HOURS = 12
MOVIE_UPPER_HOURS = 24
BLOCK_SIZE = 4                       # steps per adjoint block (notebook cell 15); sensitivities exist at multiples of it
ANIMATION_HOURS = 3                  # one animation frame every 3 h: 96 frames over 12 days (approved plan, 2026-10-14)
NORTH_PACIFIC_EXTENT = [140, 250, 10, 65]   # lon/lat extent of the forecast maps (notebook cell 13)
SENSITIVITY_EXTENT = [110, 260, -5, 65]     # lon/lat extent of the sensitivity maps (notebook cell 18)
# Ocean initial state (user, 2026-10-16):
#   "levitus_era5_sst" -- Levitus annual-mean T/S, ERA5 SST blended into a fixed 50 m mixed layer
#                         (global_latlon.blend_observed_sst); currents at rest.
#   "glorys_ts"        -- GLORYS12V1 T/S at the start (glorys_initial.py, T255_GLORYS_FILE); currents at rest.
#   "glorys_tsuv"      -- as glorys_ts, plus GLORYS u/v (test: run_ocean_init_test.py; user, 2026-10-30).
#   "glorys_tsuv_ssh"  -- as glorys_tsuv, plus GLORYS SSH (zos minus its area mean) as the free surface.
# glorys_tsuv_ssh from 2026-10-30 (user; the least start-up shock, run_ocean_init_test.py, LESSONS_LEARNED.md);
# the peak suite's glorys_ts runs (output/ar_cases_peak_glorys_ts) were deleted 2026-11-09 (user;
# figures in git history, results.npz files not kept).
OCEAN_INITIAL = "glorys_tsuv_ssh"
OCEAN_INITIAL_CHOICES = ("levitus_era5_sst", "glorys_ts", "glorys_tsuv", "glorys_tsuv_ssh")
if OCEAN_INITIAL not in OCEAN_INITIAL_CHOICES:
    raise ValueError(f"OCEAN_INITIAL={OCEAN_INITIAL!r}; choose from {OCEAN_INITIAL_CHOICES}")
# Each ocean start writes its own directory, so a new run does not overwrite another start's results.
OUTPUT = "output/t255_veros_ar_sensitivity" + ("" if OCEAN_INITIAL == "levitus_era5_sst" else f"_{OCEAN_INITIAL}")
if CASE:
    OUTPUT = f"{AR_SUITE}/{CASE}"
# T255_OUTPUT redirects the results, so a rerun does not overwrite a suite's saved ones (run_ar_peak.sbatch).
OUTPUT = os.environ.get("T255_OUTPUT") or OUTPUT
# The notebook cells cited above are in 02_t255_veros_ar_sensitivity.ipynb at commit a283f6e
# (git show a283f6e:jcm_jem_veros/02_t255_veros_ar_sensitivity.ipynb).

start = np.datetime64(START)
STEPS_PER_DAY = 24 // COUPLING_HOURS
N_STEPS = DAYS * STEPS_PER_DAY

INTEGRAND_UNITS = {"precip_ocean": "mm/day", "precip_land": "mm/day", "ivt_ocean": "kg m$^{-1}$ s$^{-1}$"}
INTEGRAND_TITLES = {"precip_ocean": "ocean-box precipitation", "precip_land": "West-Coast land precipitation",
                    "ivt_ocean": "ocean-box |IVT|"}


class Timeline:
    """Step bookkeeping of one model's run of the experiment: its start and the length of the steps
    at which it saves box means and sensitivities (1 h for JCM-Veros; 6 h for SamudrACE,
    whose atmosphere steps 6 h, samudrace/run_samudrace_ar_sensitivity.py). Days are numbered from 1:
    day 1 is the start, 00-24 h. Step ``k`` runs from ``k * step_hours`` to ``(k + 1) * step_hours``
    hours after the start. The module-level names below are this experiment's default timeline."""

    def __init__(self, start_date, step_hours):
        self.start = np.datetime64(start_date)
        self.step_hours = int(step_hours)
        if 24 % self.step_hours:
            raise ValueError(f"step_hours={step_hours} does not divide a day")
        self.steps_per_day = 24 // self.step_hours
        self.n_steps = DAYS * self.steps_per_day
        # One day before the window (day 5, 00 UTC): the short-lead perturbation start of JCM-Veros.
        self.k_pre_window = self.step_of(WINDOW[0] - 1)

    def step_of(self, day, hour=0):
        """Index of the step that starts at ``hour`` on 1-based ``day``."""
        return (day - 1) * self.steps_per_day + hour // self.step_hours

    def day_label(self, k):
        """Label of the state at the start of step ``k``, e.g. 'day 4, 12 UTC (2022-12-24)'. The hour is
        always shown, so states 12 h apart on the same day cannot be mistaken for each other."""
        hours = int(k) * self.step_hours
        day, hour = hours // 24 + 1, hours % 24
        date = self.start + np.timedelta64(day - 1, "D")
        return f"day {day}, {hour:02d} UTC ({date})"

    def lead_label(self, name, k):
        """How far the state at step ``k`` lies before the start of cost ``name``'s averaging period,
        e.g. '12 h before day 10 starts', or 'inside days 6-9'."""
        d0, d1 = COSTS[name][1]
        period = f"days {d0}-{d1}" if d0 != d1 else f"day {d0}"
        lead = (self.step_of(d0) - int(k)) * self.step_hours
        if lead <= 0:
            return f"inside {period}"
        amount = f"{lead} h" if lead < 24 else f"{lead / 24:g} day" + ("" if lead == 24 else "s")
        return f"{amount} before {period} starts" + (" (initial state)" if k == 0 else "")

    def day_weights(self, first_day, last_day):
        """Equal weights on every step of days first_day..last_day (1-based, inclusive), summing to 1."""
        w = np.zeros(self.n_steps)
        w[self.step_of(first_day):self.step_of(last_day + 1)] = 1.0 / ((last_day - first_day + 1) * self.steps_per_day)
        return w

    def cost_weights(self, name):
        return self.day_weights(*COSTS[name][1])

    def map_steps(self, name):
        """States mapped for a cost, in MAP_LEAD_HOURS order (lead time growing, so latest first): the lead is
        counted back from the end of the cost's lead_day; leads before the start are dropped. [] for a cost
        without mapped leads (day 10 of the 2022-12-21 run)."""
        d = lead_day(name)
        return [(24 * d - h) // self.step_hours for h in MAP_LEAD_HOURS.get(d, ()) if h <= 24 * d]

    def map_lead_label(self, name, k):
        """'12 h lead time', '4 day lead time': how far step ``k`` lies before the end of the cost's lead_day."""
        h = 24 * lead_day(name) - int(k) * self.step_hours
        return f"{h} h lead time" if h < 24 else f"{h // 24:g} day lead time"

    def upper_ocean_steps(self, name):
        """Steps at which the upper-ocean T/S sensitivity is kept: the map steps, day 1 and the short-lead
        perturbation start (needed by the gradient test), if before the end of the cost's averaging period."""
        end = self.step_of(COSTS[name][1][1] + 1)
        movie = set(self.movie_steps(MOVIE_HOURS)) if CASE and name == MOVIE_COST else set()
        return sorted(k for k in set(self.map_steps(name)) | {0, self.k_pre_window} | movie if k < end)

    def movie_steps(self, hours):
        """Steps of the movie frames, every ``hours`` of lead time before the end of MOVIE_COST's last day, from
        ``hours`` back to the initial state (lead time growing)."""
        end_h = 24 * COSTS[MOVIE_COST][1][1]
        return [(end_h - h) // self.step_hours for h in range(hours, end_h + 1, hours)
                if (end_h - h) % self.step_hours == 0]


def lead_day(name):
    """The day whose end map lead times count back from: the cost's first day, or its last (MAP_LEAD_FROM_LAST_DAY)."""
    return COSTS[name][1][1 if MAP_LEAD_FROM_LAST_DAY else 0]


TIMELINE = Timeline(START, COUPLING_HOURS)
step_of, day_label, lead_label, day_weights = (TIMELINE.step_of, TIMELINE.day_label, TIMELINE.lead_label,
                                               TIMELINE.day_weights)
K_PRE_WINDOW = TIMELINE.k_pre_window


# cost name -> (integrand, averaging period (first day, last day))
COSTS = {f"{integrand}_days{WINDOW[0]}-{WINDOW[1]}": (integrand, WINDOW) for integrand in INTEGRAND_UNITS}
COSTS.update({f"{integrand}_day{d}": (integrand, (d, d))
              for integrand in ("precip_ocean", "ivt_ocean") for d in SINGLE_DAYS})
PRIMARY = f"precip_ocean_days{WINDOW[0]}-{WINDOW[1]}"
WINDOW_COSTS = [name for name, (_, period) in COSTS.items() if period == WINDOW]


cost_weights = TIMELINE.cost_weights


def cost_title(name):
    integrand, (d0, d1) = COSTS[name]
    period = f"days {d0}-{d1}" if d0 != d1 else f"day {d0}"
    return f"{INTEGRAND_TITLES[integrand]}, {period}"


map_steps, upper_ocean_steps = TIMELINE.map_steps, TIMELINE.upper_ocean_steps


def in_box(box, lon, lat, inclusive=True):
    """(lon, lat) mask of ``box``; longitudes in degrees east. ``inclusive=False`` excludes the bounds."""
    lon = np.asarray(lon)[:, None] % 360
    lat = np.asarray(lat)[None, :]
    if inclusive:
        return ((lat >= box["lat"][0]) & (lat <= box["lat"][1]) & (lon >= box["lon"][0]) & (lon <= box["lon"][1]))
    return ((lat > box["lat"][0]) & (lat < box["lat"][1]) & (lon > box["lon"][0]) & (lon < box["lon"][1]))


# Keys of config_json() a model's run may set to its own values: when it starts, the step of its saved
# series (STEP_HOURS, defaulting to COUPLING_HOURS), how often it couples, its adjoint block and its ocean
# start. Everything else (days, boxes, costs, depths, perturbation) is the shared experiment and must match.
MODEL_CONFIG_KEYS = ("START", "STEP_HOURS", "COUPLING_HOURS", "BLOCK_SIZE", "OCEAN_INITIAL")


def config_json(**model_values):
    """Everything a figure depends on besides the saved arrays, as a canonical JSON string.
    ``model_values`` override MODEL_CONFIG_KEYS for another model's run (e.g. SamudrACE's start and step)."""
    unknown = set(model_values) - set(MODEL_CONFIG_KEYS)
    if unknown:
        raise ValueError(f"config_json: {sorted(unknown)} are not model keys {MODEL_CONFIG_KEYS}")
    return json.dumps({**dict(
        START=START, DAYS=DAYS, WINDOW=WINDOW, SINGLE_DAYS=SINGLE_DAYS, COUPLING_HOURS=COUPLING_HOURS,
        BOX=BOX, LAND_BOX=LAND_BOX, UPPER_OCEAN_BOXES=UPPER_OCEAN_BOXES,
        DEPTH_MAX=DEPTH_MAX, BLOCK_SIZE=BLOCK_SIZE, ANIMATION_HOURS=ANIMATION_HOURS, OCEAN_INITIAL=OCEAN_INITIAL,
        COSTS={k: [v[0], list(v[1])] for k, v in COSTS.items()},
    ), **(dict(CASE=CASE) if CASE else {}), **(dict(EXPERIMENT=EXPERIMENT) if EXPERIMENT else {}),
        **model_values}, sort_keys=True)


def shared_config(config):
    """The parts of a saved config_json() string that every model's run must share. Costs (and single days) a run
    saved beyond today's COSTS are left out, so results keep plotting after a cost is dropped (the suite's day-6
    costs, user 2026-10-27); a cost missing from the run still makes the configs differ."""
    shared = {k: v for k, v in json.loads(config).items() if k not in MODEL_CONFIG_KEYS}
    shared["COSTS"] = {k: v for k, v in shared["COSTS"].items() if k in COSTS}
    shared["SINGLE_DAYS"] = [d for d in shared["SINGLE_DAYS"] if d in SINGLE_DAYS]
    return shared
