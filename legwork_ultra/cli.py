"""Command line entry point.

    legwork --gpx course.gpx --hours 22 --start "2027-09-24T08:00"
"""
from __future__ import annotations

import argparse
import datetime as dt
import xml.etree.ElementTree as ET
from pathlib import Path

from .aidstations import CREW, FOOD, derive_legs, load_stations, load_stations_csv
from .checkpoint import leg_overrides, load_checkpoint
from .climbs import find_climbs
from .conditions import course_weather
from .crosscheck import cross_check, load_models, models_url_for
from .gear import load_gear, pack_weight_g
from .grid import solve_grid
from .nutrition import FuelTargets, build_fuel_plan, load_products
from .pacing import FatigueCurve, build_plan
from .race import RaceConfig, load_race_config
from .report import build_html, write_html
from .results import load_all_fields
from .route import Route
from .solar import DEFAULT_TZ_HOURS, darkness_intervals, solar_day
from .thermal import DRY_ADIABATIC_C_PER_KM, STANDARD_LAPSE_C_PER_KM
from .weather import load_forecast, load_open_meteo_forecast

DEFAULT_HOURS = 22.0
DEFAULT_OUT = "race-plan.html"
DEFAULT_RACE = "race.toml"
DEFAULT_STATIONS = "stations.csv"
DEFAULT_NUTRITION = "nutrition.csv"
DEFAULT_GEAR = "gear.csv"
DEFAULT_WEATHER = "windguru_forecast.md"
DEFAULT_CROSSCHECK = "open_meteo_forecast.json"


#: A capability spelling no station carries, so `derive_legs` finds no cut point
#: and hands back one leg over the whole course. Carrying everything from the
#: start is the default; --drop-bags restores CREW as the handover capability.
NO_HANDOVER = "No handover"


def _read(path: Path, load, *args):
    """`load(path, *args)` for a file the runner supplied.

    A file the loader refuses ends the run with one line, never a traceback.
    The loaders' own messages already name the file and line; the two failures
    that cannot -- text that is not UTF-8, and a GPX that is not XML -- are
    named here, because Python's messages for them give only an offset.
    """
    try:
        return load(path, *args)
    except UnicodeDecodeError:
        raise SystemExit("{}: not UTF-8 text; save it as UTF-8".format(path))
    except ET.ParseError as err:
        raise SystemExit("{}: not a readable GPX file ({})".format(path, err))
    except ValueError as err:
        raise SystemExit(str(err))


def find_gpx(directory: Path) -> Path:
    """The GPX to use when none is named. Errors rather than guessing wrong."""
    candidates = sorted(directory.glob("*.gpx"))
    if not candidates:
        raise SystemExit("no .gpx found in {}; pass --gpx".format(directory))
    if len(candidates) > 1:
        names = ", ".join(p.name for p in candidates)
        raise SystemExit("several .gpx files ({}); pass --gpx".format(names))
    return candidates[0]


def _find_optional(
    named: Path | None,
    from_race: Path | None,
    directory: Path,
    default_name: str,
    missing_label: str,
) -> Path | None:
    """Resolve an optional input file with strict explicit-path checking."""
    chosen = named if named is not None else from_race
    if chosen is not None:
        if not chosen.exists():
            raise SystemExit("no {} at {}".format(missing_label, chosen))
        return chosen
    default = directory / default_name
    return default if default.exists() else None


def find_nutrition(named: Path | None, directory: Path) -> Path | None:
    return _find_optional(named, None, directory, DEFAULT_NUTRITION, "product table")


def find_gear(named: Path | None, directory: Path) -> Path | None:
    return _find_optional(named, None, directory, DEFAULT_GEAR, "gear list")


def find_weather(named: Path | None, directory: Path) -> Path | None:
    return _find_optional(named, None, directory, DEFAULT_WEATHER, "weather forecast")


def find_crosscheck(named: Path | None, directory: Path) -> Path | None:
    return _find_optional(named, None, directory, DEFAULT_CROSSCHECK, "model forecast")


def find_stations(named: Path | None, directory: Path) -> Path | None:
    return _find_optional(named, None, directory, DEFAULT_STATIONS, "stations table")


def find_race(named: Path | None, directory: Path) -> RaceConfig | None:
    """Load `race.toml` if explicitly named or present in `directory`."""
    if named is not None:
        if not named.exists():
            raise SystemExit("no race config at {}".format(named))
        return _read(named, load_race_config)
    default = directory / DEFAULT_RACE
    if default.exists():
        return _read(default, load_race_config)
    return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="legwork",
        description="Turn a GPX course into an hour-by-hour pacing, fuelling, and cue-card plan.",
    )
    p.add_argument("--race", type=Path,
                   help="Race config TOML. Default " + DEFAULT_RACE
                        + " if it exists.")
    p.add_argument("--title", type=str, default=None,
                   help="Report and mobile deck title. Default: race.toml name "
                        "or GPX track name.")
    p.add_argument("--gpx", type=Path,
                   help="Course file. Default: race.toml gpx, or the only .gpx "
                        "in the working directory.")
    p.add_argument("--hours", type=float, default=None,
                   help="Target finish time in hours. Default {:g}.".format(DEFAULT_HOURS))
    p.add_argument("--fatigue", type=float, default=None, metavar="PCT",
                   help="How much longer the same ground takes at the finish "
                        "than at the start, in percent. Default {:g}; 0 turns "
                        "fatigue off. Borrowed from other races, not fitted "
                        "to you.".format(FatigueCurve().slowdown * 100.0))
    p.add_argument("--start", default=None,
                   help="Race start, ISO 8601 local time (required unless set "
                        "in race.toml).")
    p.add_argument("--out", type=Path, default=None,
                   help="Where to write the report. Default " + DEFAULT_OUT)
    p.add_argument("--mobile", type=Path, nargs="?", const=Path(""),
                   default=None,
                   help="Export mobile in-race cue cards HTML (defaults to "
                        "<out_stem>-mobile.html).")
    p.add_argument("--no-mobile", action="store_true",
                   help="Do not export the mobile in-race cue cards HTML.")
    p.add_argument("--advertised-km", type=float, default=None,
                   help="Optional advertised distance in km for the report footer.")
    p.add_argument("--advertised-ascent", type=float, default=None,
                   help="Optional advertised ascent in m for the report footer.")
    p.add_argument("--results-dir", type=Path, default=Path("."),
                   help="Base directory for relative results CSVs.")
    p.add_argument("--tz", type=float, default=None,
                   help="UTC offset in hours for sunrise and sunset. "
                        "Default {:g} (UTC).".format(DEFAULT_TZ_HOURS))
    p.add_argument("--stations", type=Path,
                   help="Aid stations CSV (name, km, capabilities, cutoff). "
                        "Default " + DEFAULT_STATIONS
                        + " if it exists; otherwise reads GPX waypoints.")
    p.add_argument("--nutrition", type=Path,
                   help="Product table CSV. Default " + DEFAULT_NUTRITION
                        + " if it exists; without one the fuelling sections "
                          "are simply omitted.")
    p.add_argument("--gear", type=Path,
                   help="Kit list CSV. Default " + DEFAULT_GEAR
                        + " if it exists; without one the gear and pack-weight "
                          "sections are simply omitted.")
    p.add_argument("--carbs-per-hour", type=float, default=75.0,
                   help="Carbohydrate target per hour of moving time. "
                        "Default 75.")
    p.add_argument(
        "--sodium-band", nargs=2, type=float, metavar=("LOW", "HIGH"),
        default=[300.0, 800.0],
        help="sodium guidance band in mg per hour of moving time "
             "(default: 300 800). The plan is solved to stay inside it; "
             "there is no sweat rate here, so this is guidance and not "
             "physics.",
    )
    p.add_argument("--station-carbs", type=float, default=None,
                   help="Carbohydrate credited at each food station, grams, "
                        "taken off the leg that starts there. Default 0 -- the "
                        "plan assumes nothing is eaten at the tables.")
    p.add_argument("--fluid", type=float, default=None,
                   help="Fluid target in ml per hour of moving time. Reported "
                        "and flagged, never solved. Default 500.")
    p.add_argument("--drink-mix-per-leg", type=int, default=None,
                   help="Drink-mix units per leg. A water constraint: one "
                        "sachet needs roughly 500 ml. Default 2.")
    p.add_argument("--checkpoint", type=Path,
                   help="Saved dial positions, as written by the report's Save "
                        "button. Overridden by an explicit dial flag.")
    p.add_argument("--caffeine-cap", type=float, default=400.0,
                   help="Caffeine for the whole race, mg. Default 400.")
    p.add_argument("--caffeine-spike-mg", type=float, default=100.0,
                   help="Caffeine wanted at each spike, mg, rounded to whole "
                        "units of whatever the shelf offers. Default 100.")
    p.add_argument("--caffeine-onset-min", type=float, default=45.0,
                   help="Minutes from swallowing to peak, used to time the "
                        "spikes. Default 45.")
    p.add_argument("--drop-bags", action="store_true",
                   help="Split the food into drop bags at the stations where "
                        "crew may hand over kit. Off by default: everything "
                        "is carried from the start.")
    p.add_argument("--weather", type=Path,
                   help="Weather forecast file (Windguru markdown or saved "
                        "Open-Meteo JSON). Default " + DEFAULT_WEATHER
                        + " if it exists; without one the weather columns "
                          "are simply omitted.")
    p.add_argument("--forecast-ele", type=float, default=None,
                   help="Height of the forecast point in metres. Overrides "
                        "the file's Location line; without either, the "
                        "forecast is shown unadjusted.")
    p.add_argument("--lapse-rate", type=float, default=None,
                   help="Cooling with height, C per km, used to carry the "
                        "forecast to the course. Default {} (the standard "
                        "atmosphere); an assumption, not a measurement."
                        .format(STANDARD_LAPSE_C_PER_KM))
    p.add_argument("--crosscheck", type=Path,
                   help="Other models' temperatures for the forecast point, "
                        "saved from Open-Meteo, to hold the forecast "
                        "against. Default " + DEFAULT_CROSSCHECK
                        + " if it exists; without one the summary prints "
                          "the address to save it from.")
    p.add_argument("--quiet", action="store_true",
                   help="Write the report without printing a summary.")
    args = p.parse_args(argv)
    if args.lapse_rate is not None and not 0.0 <= args.lapse_rate <= DRY_ADIABATIC_C_PER_KM:
        p.error("--lapse-rate must be between 0 and {} C per km".format(
            DRY_ADIABATIC_C_PER_KM))
    if args.fatigue is not None and not 0.0 <= args.fatigue <= 100.0:
        p.error("--fatigue must be between 0 and 100 percent")
    if args.hours is not None and args.hours <= 0.0:
        p.error("--hours must be positive")
    if args.sodium_band[0] >= args.sodium_band[1]:
        p.error("--sodium-band needs LOW below HIGH")

    return args


#: Where each dial sits when nothing says otherwise. Runner's numbers, not the
#: race's: a credit of zero is the conservative reading of an aid station whose
#: table nobody has seen, and 500 ml/h is the middle of the guidance band.
DIAL_DEFAULTS: dict[str, float | int] = {
    "station_carbs_g": 0.0,
    "drink_mix_per_leg": 2,
    "fluid_ml_per_hour": 500.0,
}


def resolve_dials(args, cp) -> dict[str, float | int]:
    """Built-in default, then the checkpoint, then an explicit flag.

    The three dial flags default to `None` rather than to their values, because
    zero grams of station food is a real position and has to be
    distinguishable from not having been asked for.
    """
    resolved = dict(DIAL_DEFAULTS)
    if cp is not None:
        resolved.update(cp.dials)
    flags = {
        "station_carbs_g": args.station_carbs,
        "drink_mix_per_leg": args.drink_mix_per_leg,
        "fluid_ml_per_hour": args.fluid,
    }
    resolved.update({k: v for k, v in flags.items() if v is not None})
    return resolved


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cwd = Path(".")
    race_cfg = find_race(args.race, cwd)

    # Layering: built-in default -> race.toml -> explicit CLI flag.
    gpx_choice = args.gpx or (race_cfg.gpx if race_cfg else None)
    if gpx_choice is not None:
        if not gpx_choice.exists():
            raise SystemExit("no course GPX at {}".format(gpx_choice))
        gpx = gpx_choice
    else:
        gpx = find_gpx(cwd)

    start_str = args.start or (race_cfg.start if race_cfg else None)
    if not start_str:
        raise SystemExit("no start time; pass --start ISO-8601 or set start in race.toml")
    try:
        start = dt.datetime.fromisoformat(start_str)
    except ValueError as err:
        raise SystemExit("invalid --start {}: {}".format(start_str, err))

    hours = (
        args.hours if args.hours is not None
        else (race_cfg.hours if race_cfg and race_cfg.hours is not None else DEFAULT_HOURS)
    )
    if hours <= 0.0:
        raise SystemExit("target hours must be positive")

    tz = (
        args.tz if args.tz is not None
        else (race_cfg.tz if race_cfg and race_cfg.tz is not None else DEFAULT_TZ_HOURS)
    )
    fatigue_pct = (
        args.fatigue if args.fatigue is not None
        else (race_cfg.fatigue if race_cfg else None)
    )
    if fatigue_pct is not None and not 0.0 <= fatigue_pct <= 100.0:
        raise SystemExit("--fatigue must be between 0 and 100 percent")

    lapse_rate = (
        args.lapse_rate if args.lapse_rate is not None
        else (race_cfg.lapse_rate if race_cfg and race_cfg.lapse_rate is not None
              else STANDARD_LAPSE_C_PER_KM)
    )
    if not 0.0 <= lapse_rate <= DRY_ADIABATIC_C_PER_KM:
        raise SystemExit("--lapse-rate must be between 0 and {} C per km".format(
            DRY_ADIABATIC_C_PER_KM))

    forecast_ele = (
        args.forecast_ele if args.forecast_ele is not None
        else (race_cfg.forecast_ele if race_cfg else None)
    )
    out_path = (
        args.out if args.out is not None
        else (race_cfg.out if race_cfg and race_cfg.out is not None else Path(DEFAULT_OUT))
    )
    advertised_km = (
        args.advertised_km if args.advertised_km is not None
        else (race_cfg.advertised_km if race_cfg else None)
    )
    advertised_ascent = (
        args.advertised_ascent if args.advertised_ascent is not None
        else (race_cfg.advertised_ascent_m if race_cfg else None)
    )

    route = _read(gpx, Route.from_gpx)
    title = (
        args.title if args.title is not None
        else (race_cfg.name if race_cfg and race_cfg.name else (route.name or gpx.stem))
    )
    fatigue = None if fatigue_pct is None else FatigueCurve(fatigue_pct / 100.0)
    plan = build_plan(route, target_hours=hours, start_time=start,
                      fatigue=fatigue)
    climbs = find_climbs(route)
    editions = race_cfg.editions if race_cfg else ()
    try:
        fields = load_all_fields(args.results_dir, editions=editions)
    except ValueError as err:
        raise SystemExit(str(err))

    lat, lon = float(route.lat[0]), float(route.lon[0])
    dark = darkness_intervals(start, plan.finish_time, lat, lon, tz)

    stations_path = _find_optional(
        args.stations, race_cfg.stations if race_cfg else None,
        cwd, DEFAULT_STATIONS, "stations table",
    )
    if stations_path is not None:
        stations = _read(stations_path, load_stations_csv, route, plan)
    else:
        stations = _read(gpx, load_stations, route, plan)

    food_legs = derive_legs(route, stations, FOOD, plan=plan, dark=dark)
    handover = CREW if args.drop_bags else NO_HANDOVER
    carry_legs = derive_legs(route, stations, handover, plan=plan, dark=dark)

    cp = None
    if args.checkpoint is not None:
        if not args.checkpoint.exists():
            raise SystemExit("no checkpoint at {}".format(args.checkpoint))
        cp = _read(args.checkpoint, load_checkpoint)
    dials = resolve_dials(args, cp)

    gear = None
    gear_path = _find_optional(
        args.gear, race_cfg.gear if race_cfg else None,
        cwd, DEFAULT_GEAR, "gear list",
    )
    if gear_path is not None:
        gear = _read(gear_path, load_gear)
        if cp is not None and cp.exclude_gear:
            try:
                gear = gear.excluding(cp.exclude_gear)
            except ValueError as err:
                raise SystemExit("{}: exclude_gear: {}".format(args.checkpoint, err))

    fuel = None
    grid = None
    nutrition = _find_optional(
        args.nutrition, race_cfg.nutrition if race_cfg else None,
        cwd, DEFAULT_NUTRITION, "product table",
    )
    if nutrition is not None:
        products = _read(nutrition, load_products)
        targets = FuelTargets(
            carbs_per_hour=args.carbs_per_hour,
            caffeine_cap_mg=args.caffeine_cap,
            caffeine_spike_mg=args.caffeine_spike_mg,
            caffeine_onset_min=args.caffeine_onset_min,
            sodium_band=(args.sodium_band[0], args.sodium_band[1]),
            **dials,
        )
        try:
            overrides = (leg_overrides(cp, food_legs, products)
                         if cp is not None else {})
        except ValueError as err:
            raise SystemExit(str(err))
        fuel = build_fuel_plan(food_legs, products, targets,
                               carry_legs=carry_legs, dark=dark,
                               overrides=overrides)
        grid = solve_grid(food_legs, products, targets, dark=dark,
                          overrides=overrides)

    weather = None
    weather_path = _find_optional(
        args.weather, race_cfg.weather if race_cfg else None,
        cwd, DEFAULT_WEATHER, "weather forecast",
    )
    if weather_path is not None:
        if weather_path.suffix.casefold() == ".json":
            forecast = _read(weather_path, load_open_meteo_forecast, tz)
        else:
            forecast = _read(weather_path, load_forecast, plan.start_time.year,
                             plan.start_time.month)
        weather = course_weather(plan, forecast, lapse_rate,
                                 forecast_ele=forecast_ele)

    check = None
    check_path = _find_optional(
        args.crosscheck, race_cfg.crosscheck if race_cfg else None,
        cwd, DEFAULT_CROSSCHECK, "model forecast",
    )
    if check_path is not None and weather is None:
        if args.crosscheck is not None or (race_cfg and race_cfg.crosscheck is not None):
            raise SystemExit("{}: no forecast, so nothing to check; pass "
                             "--weather".format(check_path))
        check_path = None
    if check_path is not None:
        models = _read(check_path, load_models, tz)
        check = cross_check(weather.forecast, models, plan.start_time,
                            plan.finish_time, lat=lat, lon=lon,
                            tz_hours=tz, lapse_c_per_km=lapse_rate,
                            forecast_ele=forecast_ele)

    html = build_html(
        route, plan, climbs, fields, dark,
        stations=stations, fuel=fuel, gear=gear, grid=grid,
        weather=weather, crosscheck=check,
        title=title, advertised_km=advertised_km,
        advertised_ascent_m=advertised_ascent,
    )

    out = write_html(out_path, html)

    packing_path = None
    if fuel is not None:
        from .packing import packing_csv

        packing_path = Path(out_path).with_name(
            f"{Path(out_path).stem}-packing.csv")
        packing_path.write_text(packing_csv(fuel, gear), encoding="utf-8")

    if args.no_mobile:
        mobile_path = None
    elif args.mobile is not None and str(args.mobile) not in ("", "."):
        mobile_path = args.mobile
    else:
        out_p = Path(out_path)
        mobile_path = out_p.with_name(f"{out_p.stem}-mobile.html")

    mobile_size_kb = 0.0
    if mobile_path is not None:
        from .mobile import build_mobile_deck, render_mobile_html

        deck = build_mobile_deck(
            route=route,
            plan=plan,
            legs=food_legs,
            fuel_plan=fuel,
            conditions=weather,
            dark=dark,
            title=title,
            crosscheck=check,
        )
        mobile_html = render_mobile_html(deck)
        mobile_path.write_text(mobile_html, encoding="utf-8")
        mobile_size_kb = len(mobile_html.encode("utf-8")) / 1024.0

    if not args.quiet:
        summarise(route, plan, climbs, fields, dark, lat, lon, tz, out,
                  stations=stations, fuel=fuel, nutrition=nutrition,
                  gear=gear, gear_path=gear_path, dials=dials,
                  checkpoint=args.checkpoint, weather=weather,
                  weather_path=weather_path, check=check,
                  check_path=check_path)
        if mobile_path is not None:
            print(f"Mobile cue cards:  {mobile_path} ({mobile_size_kb:.1f} KB)")
        if packing_path is not None:
            print(f"Packing list:      {packing_path}")
    return 0


def hand_set_words(fuel) -> str:
    """Every leg the runner set, in words, or "" when none was.

    ASCII, like the rest of the summary: a Windows console in a legacy code
    page cannot print a multiplication sign.
    """
    parts = []
    for lf in fuel.legs:
        o, words = lf.override, []
        if o.station_carbs_g is not None:
            words.append("{:.0f} g credit".format(o.station_carbs_g))
        if o.drink_mix is not None:
            words.append("{} drink mix".format(o.drink_mix))
        if lf.nudge_words:
            words.append(lf.nudge_words)
        if words:
            parts.append("leg {}: {}".format(lf.leg.index, ", ".join(words)))
    return "; ".join(parts)


def summarise(route, plan, climbs, fields, dark, lat, lon, tz, out,
              stations=None, fuel=None, nutrition=None, gear=None,
              gear_path=None, dials=None, checkpoint=None,
              weather=None, weather_path=None, check=None,
              check_path=None) -> None:
    """A short stdout report, so the tool is usable without opening the HTML."""
    day = solar_day(plan.start_time.date(), lat, lon, tz)
    dark_hours = sum((b - a).total_seconds() for a, b in dark) / 3600.0
    ups = [c for c in climbs if c.is_climb]

    print("Course     {:.2f} km, {:,.0f} m ascent ({:,.0f} m raw)".format(
        route.dist[-1] / 1000.0, route.total_ascent, route.total_ascent_raw))
    print("Plan       {:.1f} h, {} segments, scale {:.3f}".format(
        plan.target_hours, len(plan.segments), plan.scale))
    print("Model      {:.1f} km/h flat, {:,.0f} m/h up, {:,.0f} m/h down"
          .format(plan.model.flat_kmh, plan.model.climb_mh,
                  plan.model.descent_mh))
    print("Clock      start {}, finish {}".format(
        plan.start_time.strftime("%a %d %b %H:%M"),
        plan.finish_time.strftime("%a %d %b %H:%M")))
    if day.sunrise is None or day.sunset is None:
        print("Light      no sunrise/sunset (polar day/night), {:.1f} h of darkness"
              .format(dark_hours))
    else:
        print("Light      sunrise {}, sunset {}, {:.1f} h of darkness".format(
            day.sunrise.strftime("%H:%M"), day.sunset.strftime("%H:%M"),
            dark_hours))
    print("Climbs     {} sustained climbs, {:,.0f} m of the ascent".format(
        len(ups), sum(c.gain for c in ups)))

    if stations:
        gated = [st for st in stations if st.gate is not None]
        print("Stations   {} waypoints, {} with food, {} with a cut-off"
              .format(len(stations),
                      sum(1 for st in stations if st.has(FOOD)), len(gated)))

    if fuel is not None:
        longest = max(fuel.legs, key=lambda lf: lf.leg.hours)
        carried = ("{} drop bags".format(len(fuel.carry))
                   if len(fuel.carry) > 1 else "all carried from the start")
        print("Legs       {} food legs, {}; longest carry {:.1f} h "
              "(km {:.0f} to {:.0f})".format(
                  len(fuel.legs), carried, longest.leg.hours,
                  longest.leg.start_km, longest.leg.end_km))
        if dials is not None:
            print("Dials      {:.0f} g station food per stop, {} sachets per leg, "
                  "{:.0f} ml/h fluid{}".format(
                      dials["station_carbs_g"], dials["drink_mix_per_leg"],
                      dials["fluid_ml_per_hour"],
                      " [{}]".format(checkpoint) if checkpoint else ""))
        by_hand = hand_set_words(fuel)
        if by_hand:
            print("By hand    " + by_hand)
        print("Fuel       {:,.0f} g carbs of {:,.0f} target, {:.2f} kg, "
              "{:,.0f} kcal [{}]".format(
                  fuel.total_carbs, fuel.total_target_carbs,
                  fuel.total_weight_g / 1000.0, fuel.total_kcal, nutrition))
        if fuel.spikes:
            print("Caffeine   {} spikes, {:.0f} of {:.0f} mg: {}".format(
                len(fuel.spikes), fuel.total_caffeine_mg,
                fuel.targets.caffeine_cap_mg,
                ", ".join("{} leg {}".format(
                    s.swallow.strftime("%a %H:%M"), s.leg_index)
                    for s in fuel.spikes)))
        band = fuel.targets.sodium_band
        flagged = fuel.flagged_legs
        print("Sodium     mean {:,.0f} mg/h; {} of {} legs outside "
              "{:.0f}-{:.0f} mg/h{}".format(
                  fuel.mean_sodium_mg_per_hour, len(flagged), len(fuel.legs),
                  band[0], band[1],
                  " [" + ", ".join(
                      "{} {}".format(lf.leg.index, lf.sodium_flag(band))
                      for lf in flagged) + "]" if flagged else ""))
        strong = fuel.concentrated_legs
        print("Fluid      {:.0f} ml/h ({}), {:,.0f} ml total; {} of {} legs "
              "over-concentrated{}".format(
                  fuel.targets.fluid_ml_per_hour,
                  fuel.fluid_flag() or "in band", fuel.total_fluid_ml,
                  len(strong), len(fuel.legs),
                  " [" + ", ".join(str(lf.leg.index) for lf in strong) + "]"
                  if strong else ""))
        print("Credit     {:.0f} g per food station, {} of {} legs "
              "credited".format(
                  fuel.targets.station_carbs_g,
                  sum(1 for lf in fuel.legs if lf.station_credit_g),
                  len(fuel.legs)))

    if gear is not None:
        print("Gear       {} items, {:,.0f} g in the pack, {:,.0f} g worn, "
              "{:,.0f} g in hand [{}]".format(
                  len(gear), gear.pack_g, gear.worn_g, gear.hand_g, gear_path))
        if fuel is not None:
            print("Pack       {:.2f} kg at the start: {:,.0f} g food plus "
                  "{:,.0f} g pack gear, fluid excluded".format(
                      pack_weight_g(fuel.total_weight_g, gear) / 1000.0,
                      fuel.total_weight_g, gear.pack_g))

    if weather is not None:
        f = weather.forecast
        where = _ascii(f.name) if f.name else "the forecast point"
        height = (" {:,.0f} m at {:.1f} C/km".format(
                      weather.forecast_ele_m, weather.lapse_c_per_km)
                  if weather.adjusted else ", not adjusted for elevation")
        issued = ", issued " + _ascii(f.updated) if f.updated else ""
        print("Weather    {}: {}{}{}".format(weather_path, where, height,
                                             issued))
        c = weather.coldest
        if c is None:
            print("Coldest    the forecast does not reach any hour of the "
                  "plan")
        else:
            print("Coldest    {:.1f} C feels-like at km {:.1f}, {:,.0f} m, {}"
                  .format(c.feels_c, c.km, c.ele_m,
                          c.clock.strftime("%a %H:%M")))
        for line in check_lines(weather, plan, lat, lon, check, check_path):
            print(line)

    for year in sorted(fields):
        field = fields[year]
        tag = "full course" if field.comparable else "SHORT COURSE"
        print("Field {}  {} finishers, median {:.1f} h; {:.0f} h places {} "
              "({:.0f}%) [{}]".format(
                  year, len(field), field.median_hours, plan.target_hours,
                  field.placing_for(plan.target_hours),
                  field.percentile_for(plan.target_hours), tag))

    print("Report     {} ({:.1f} MB)".format(out, out.stat().st_size / 2**20))


def check_lines(weather, plan, lat, lon, check, check_path) -> list[str]:
    """The forecast against other models, in the summary's own columns.

    Without a models file it prints where to save one from, because a check
    nobody knows how to run is not a check.
    """
    if check is None:
        url = models_url_for(weather.forecast, plan.start_time,
                             plan.finish_time, lat=lat, lon=lon,
                             forecast_ele=weather.forecast_ele_m)
        if url is None:
            return ["Check      nothing to check; the forecast does not reach "
                    "the plan"]
        return ["Check      not held against other models; save this as {}:"
                .format(DEFAULT_CROSSCHECK), " " * 11 + url]

    m = check.models
    point = (" at {:.2f}, {:.2f}".format(m.lat, m.lon)
             if m.lat is not None and m.lon is not None else "")
    height = ", {:,.0f} m".format(m.ele_m) if m.ele_m is not None else ""
    lines = ["Models     {}: {}{}{}".format(
        check_path, _ascii(", ".join(m.names)), point, height)]
    n, checked = len(check.readings), len(check.checked)
    if not n:
        lines.append("Check      nothing to check; the forecast does not "
                     "reach the plan")
        return lines
    if not checked:
        lines.append("Check      nothing checked; the models do not reach "
                     "the plan")
        return lines
    unreached = ("; the models do not reach the other {}".format(n - checked)
                 if checked < n else "")
    bad = check.disagreements
    if bad:
        w = max(bad, key=lambda r: r.gap_c)
        lines.append("Check      DISAGREES at {} of {} readings; worst {}: "
                     "paste {:.1f} C, models {:.1f} to {:.1f} C{}".format(
                         len(bad), checked, w.time.strftime("%a %H:%M"),
                         w.paste_c, w.low_c, w.high_c, unreached))
    else:
        lines.append("Check      agrees at {}{} readings{}".format(
            "all " if checked == n else "", checked, unreached))
    return lines


def _ascii(text: str) -> str:
    """File text made safe for a console that may not speak UTF-8."""
    return text.encode("ascii", "replace").decode("ascii")


if __name__ == "__main__":
    raise SystemExit(main())
