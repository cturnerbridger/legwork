"""Shared session-scoped synthetic fixtures (zero external data files)."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest

from tests.synth import (
    make_alpine_course,
    make_gear_csv,
    make_products_csv,
    make_results_fixtures,
    make_weather_fixtures,
)


@pytest.fixture(scope="session")
def synth_dir(tmp_path_factory) -> Path:
    """Session directory holding generated GPX, CSV, and forecast fixtures."""
    return tmp_path_factory.mktemp("synth")


@pytest.fixture(scope="session")
def alpine_gpx_path(synth_dir: Path) -> Path:
    return make_alpine_course(synth_dir / "alpine_100.gpx")


@pytest.fixture(scope="session")
def products_csv_path(synth_dir: Path) -> Path:
    return make_products_csv(synth_dir / "nutrition.csv")


@pytest.fixture(scope="session")
def gear_csv_path(synth_dir: Path) -> Path:
    return make_gear_csv(synth_dir / "gear.csv")


@pytest.fixture(scope="session")
def weather_paths(synth_dir: Path) -> tuple[Path, Path]:
    wg = synth_dir / "windguru_forecast.md"
    om = synth_dir / "open_meteo_forecast.json"
    make_weather_fixtures(wg, om)
    return wg, om


@pytest.fixture(scope="session")
def weather_md_path(weather_paths: tuple[Path, Path]) -> Path:
    return weather_paths[0]


@pytest.fixture(scope="session")
def models_json_path(weather_paths: tuple[Path, Path]) -> Path:
    return weather_paths[1]


@pytest.fixture(scope="session")
def results_dir_path(synth_dir: Path) -> Path:
    d = synth_dir / "results"
    d.mkdir(exist_ok=True)
    return d


@pytest.fixture(scope="session")
def alpine_editions(results_dir_path: Path):
    return make_results_fixtures(results_dir_path)


@pytest.fixture(scope="session")
def alpine_route(alpine_gpx_path: Path):
    """The synthetic 96 km alpine loop, parsed once per session."""
    from legwork_ultra.route import Route

    return Route.from_gpx(alpine_gpx_path)


@pytest.fixture(scope="session")
def alpine_route_raw(alpine_gpx_path: Path):
    """The same synthetic course with smoothing disabled."""
    from legwork_ultra.route import Route

    return Route.from_gpx(alpine_gpx_path, smooth_window=1)


@pytest.fixture(scope="session")
def start_time() -> dt.datetime:
    return dt.datetime(2026, 9, 25, 8, 0)


@pytest.fixture(scope="session")
def alpine_plan(alpine_route, start_time: dt.datetime):
    """A calibrated 22-hour plan for the synthetic alpine course."""
    from legwork_ultra.pacing import build_plan

    return build_plan(alpine_route, target_hours=22.0, start_time=start_time)


@pytest.fixture(scope="session")
def alpine_climbs(alpine_route):
    from legwork_ultra.climbs import find_climbs

    return find_climbs(alpine_route)


@pytest.fixture(scope="session")
def alpine_dark(alpine_route, alpine_plan, start_time: dt.datetime):
    from legwork_ultra.solar import darkness_intervals

    return darkness_intervals(
        start_time,
        alpine_plan.finish_time,
        float(alpine_route.lat[0]),
        float(alpine_route.lon[0]),
        2.0,
    )


@pytest.fixture(scope="session")
def alpine_stations(alpine_gpx_path: Path, alpine_route, alpine_plan):
    from legwork_ultra.aidstations import load_stations

    return load_stations(alpine_gpx_path, alpine_route, alpine_plan)


@pytest.fixture(scope="session")
def alpine_legs(alpine_route, alpine_plan, alpine_stations, alpine_dark):
    from legwork_ultra.aidstations import FOOD, derive_legs

    return derive_legs(
        alpine_route, alpine_stations, FOOD, plan=alpine_plan, dark=alpine_dark
    )


@pytest.fixture(scope="session")
def alpine_carry_legs(alpine_route, alpine_plan, alpine_stations, alpine_dark):
    from legwork_ultra.aidstations import derive_legs
    from legwork_ultra.cli import NO_HANDOVER

    return derive_legs(
        alpine_route, alpine_stations, NO_HANDOVER, plan=alpine_plan, dark=alpine_dark
    )


@pytest.fixture(scope="session")
def alpine_crew_legs(alpine_route, alpine_plan, alpine_stations, alpine_dark):
    from legwork_ultra.aidstations import CREW, derive_legs

    return derive_legs(
        alpine_route, alpine_stations, CREW, plan=alpine_plan, dark=alpine_dark
    )


@pytest.fixture(scope="session")
def alpine_products(products_csv_path: Path):
    from legwork_ultra.nutrition import load_products

    return load_products(products_csv_path)


@pytest.fixture(scope="session")
def alpine_fuel(alpine_legs, alpine_carry_legs, alpine_products, alpine_dark):
    from legwork_ultra.nutrition import build_fuel_plan

    return build_fuel_plan(
        alpine_legs, alpine_products, carry_legs=alpine_carry_legs, dark=alpine_dark
    )


@pytest.fixture(scope="session")
def alpine_crew_fuel(alpine_legs, alpine_crew_legs, alpine_products, alpine_dark):
    from legwork_ultra.nutrition import build_fuel_plan

    return build_fuel_plan(
        alpine_legs, alpine_products, carry_legs=alpine_crew_legs, dark=alpine_dark
    )


@pytest.fixture(scope="session")
def alpine_fields(results_dir_path: Path, alpine_editions):
    from legwork_ultra.results import load_all_fields

    return load_all_fields(results_dir_path, editions=alpine_editions)


@pytest.fixture(scope="session")
def alpine_gear(gear_csv_path: Path):
    from legwork_ultra.gear import load_gear

    return load_gear(gear_csv_path)


@pytest.fixture(scope="session")
def alpine_grid(alpine_legs, alpine_products, alpine_dark):
    from legwork_ultra.grid import solve_grid
    from legwork_ultra.nutrition import FuelTargets

    return solve_grid(alpine_legs, alpine_products, FuelTargets(), dark=alpine_dark)


@pytest.fixture(scope="session")
def alpine_forecast(weather_md_path: Path):
    from legwork_ultra.weather import load_forecast

    return load_forecast(weather_md_path, 2026, 9)


@pytest.fixture(scope="session")
def alpine_weather(alpine_plan, alpine_forecast):
    from legwork_ultra.conditions import course_weather
    from legwork_ultra.thermal import STANDARD_LAPSE_C_PER_KM

    return course_weather(alpine_plan, alpine_forecast, STANDARD_LAPSE_C_PER_KM)


@pytest.fixture(scope="session")
def alpine_models(models_json_path: Path):
    from legwork_ultra.crosscheck import load_models

    return load_models(models_json_path, 2.0)


@pytest.fixture(scope="session")
def alpine_check(alpine_route, alpine_plan, alpine_forecast, alpine_models):
    from legwork_ultra.crosscheck import cross_check

    return cross_check(
        alpine_forecast,
        alpine_models,
        alpine_plan.start_time,
        alpine_plan.finish_time,
        lat=float(alpine_route.lat[0]),
        lon=float(alpine_route.lon[0]),
        tz_hours=2.0,
    )
