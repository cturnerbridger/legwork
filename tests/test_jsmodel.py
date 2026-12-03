"""The page's model, run in Node and held to the engine.

The page sums counts and Python owns every price. That split is safe only if
the page's sums are Python's sums, so the model is a set of pure functions of
the payload and a state -- no document, no Plotly -- and these tests run them
in Node and compare every field with `build_fuel_plan` at the same settings.

Skipped where Node is absent: the engine does not need it and the report does
not ship it. Nothing here is a hardcoded expectation of an allocation; every
expected value is the engine's own answer.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import replace

import pytest

from legwork_ultra import report
from legwork_ultra.checkpoint import dumps, leg_overrides, load_checkpoint
from legwork_ultra.grid import payload, solve_grid
from legwork_ultra.packing import packing_csv
from legwork_ultra.nutrition import FuelTargets, LegOverride, build_fuel_plan

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")

#: Reads a job, applies its presses, and prints every per-leg number the page
#: would write, plus the checkpoint text it would save.
DRIVER = r"""
var fs=require('fs'),job=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
var R=job.payload,S=job.S,out={legs:[],presses:[]};
R.gear=job.gear||{items:[]};
(job.presses||[]).forEach(function(p){
  out.presses.push(stepState(R,S,p[0],p[1],p[2],p[3]));
});
var caf=0;
for(var i=0;i<R.legs.length;i++){
  var lc=legCounts(R,i,S),s=legSums(R,i,lc.counts,S.master.fluid_ml_per_hour);
  caf+=s.caffeine;
  out.legs.push({counts:lc.counts,target:lc.target,carbs:s.carbs,
    weight:s.weight,kcal:s.kcal,units:s.units,ml:s.ml,rate:s.rate,
    sodiumRate:s.sodiumRate,sodiumFlag:s.sodiumFlag,fluidMl:s.fluidMl,
    perMix:s.perMix,strong:s.strong,caffeine:s.caffeine,
    caffeineFlag:s.caffeineFlag,words:nudgeWords(R,lc.applied),
    names:s.names,pinned:lc.pos.pinned});
}
out.cap=capFlag(caf,R.bands.caffeine_cap);
out.S=S;
out.text=checkpointText(R,S,job.excluded||[]);
out.packing=packingText(R,S,job.excluded||[]);
process.stdout.write(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    """The model and the driver, written once."""
    path = tmp_path_factory.mktemp("jsmodel") / "model.js"
    path.write_text(report._JS_MODEL + DRIVER, encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def engine(model, alpine_legs, alpine_products, alpine_dark, tmp_path_factory):
    """Run one state through Node and the same state through Python.

    Returns (what Node printed, the plan Python builds from the state Node
    ended in, the targets). The grid is solved from the state before the
    presses, as the report would have been; the plan from the state after,
    as the next build would be.
    """
    work = tmp_path_factory.mktemp("jobs")
    solved = {}

    def run(S, presses=(), excluded=(), gear=None):
        m = S["master"]
        targets = replace(
            FuelTargets(),
            station_carbs_g=float(m["station_carbs_g"]),
            drink_mix_per_leg=int(m["drink_mix_per_leg"]),
            fluid_ml_per_hour=float(m["fluid_ml_per_hour"]),
        )
        # A grid is three seconds; most tests start from the same state.
        state = json.dumps(S, sort_keys=True)
        if state not in solved:
            before = build_fuel_plan(alpine_legs, alpine_products, targets,
                                     dark=alpine_dark, overrides=overrides(S))
            grid = solve_grid(alpine_legs, alpine_products, targets,
                              dark=alpine_dark, overrides=overrides(S))
            solved[state] = payload(grid, before)
        job = work / "job.json"
        job.write_text(json.dumps({
            "payload": solved[state], "S": S,
            "presses": list(presses), "excluded": list(excluded),
            "gear": gear,
        }), encoding="utf-8")
        done = subprocess.run([NODE, str(model), str(job)],
                              capture_output=True, text=True, check=True,
                              encoding="utf-8")
        out = json.loads(done.stdout)
        after = build_fuel_plan(alpine_legs, alpine_products, targets,
                                dark=alpine_dark, overrides=overrides(out["S"]))
        return out, after, targets

    return run


def overrides(S):
    """The page's state as Python's overrides. JSON keys are strings."""
    legs = set(map(int, S["over"])) | set(map(int, S["nudge"]))
    return {
        i: LegOverride(
            station_carbs_g=S["over"].get(str(i), {}).get("credit"),
            drink_mix=S["over"].get(str(i), {}).get("mix"),
            nudges=tuple(S["nudge"].get(str(i), ())),
        )
        for i in legs
    }


def expected(lf, targets):
    """Every per-leg number the page writes, as the engine computes it."""
    return {
        "counts": list(lf.counts), "target": lf.target_carbs,
        "carbs": lf.carbs, "weight": lf.weight_g, "kcal": lf.kcal,
        "units": lf.units, "ml": lf.mix_ml, "rate": lf.carbs_per_hour,
        "sodiumRate": lf.sodium_mg_per_hour,
        "sodiumFlag": lf.sodium_flag(targets.sodium_band),
        "fluidMl": lf.fluid_ml, "perMix": lf.ml_per_mix_unit,
        "strong": lf.concentration_flag, "caffeine": lf.caffeine_mg,
        "caffeineFlag": lf.caffeine_flag, "words": lf.nudge_words,
        "names": ["{} \u00d7 {}".format(n, p.name) for p, n in lf.items],
        "pinned": lf.override.pinned,
    }


def mismatches(out, fuel, targets):
    """Every field where Node and Python disagree, as (leg, field, py, js)."""
    bad = []
    for lf, js in zip(fuel.legs, out["legs"]):
        for field, py in expected(lf, targets).items():
            got = js[field]
            same = (abs(py - got) < 1e-9
                    if isinstance(py, float) and got is not None
                    else py == got)
            if not same:
                bad.append((lf.leg.index, field, py, got))
    return bad


def shelf(products, **deltas):
    """A nudge vector from product names."""
    names = [p.name for p in products]
    out = [0] * len(names)
    for name, d in deltas.items():
        out[names.index(name)] = d
    return out


REST = {"master": {"station_carbs_g": 0, "drink_mix_per_leg": 2,
                   "fluid_ml_per_hour": 500}, "over": {}, "nudge": {}}


class TestTheModelIsPortable:
    def test_it_touches_neither_the_document_nor_plotly(self):
        """What makes it runnable here at all. The needles carry the dot:
        the model's own header comment says, in words, that it touches
        neither the document nor Plotly."""
        for forbidden in ("document.", "Plotly.", "window."):
            assert forbidden not in report._JS_MODEL, forbidden

    def test_it_is_ascii(self):
        report._JS_MODEL.encode("ascii")


class TestTheModelIsTheEngine:
    def test_at_rest_every_leg_matches(self, engine):
        out, fuel, targets = engine(json.loads(json.dumps(REST)))
        assert mismatches(out, fuel, targets) == []

    def test_the_runners_own_example_matches(self, engine, alpine_products):
        """Every kind of setting at once: a pinned count above the cap, one
        below it, a credit, and nudges in both directions -- including the
        gel nudge on leg 3 that clamps at zero."""
        S = {"master": {"station_carbs_g": 40, "drink_mix_per_leg": 2,
                        "fluid_ml_per_hour": 500},
             "over": {"1": {"credit": None, "mix": 4},
                      "3": {"credit": 80, "mix": None},
                      "8": {"credit": None, "mix": 1}},
             "nudge": {
                 "2": shelf(alpine_products, **{"Salt Capsule": -1, "Savoury Bites, mini pack": 2}),
                 "4": shelf(alpine_products, **{"Caffeine Tablet": -1}),
                 "3": shelf(alpine_products, **{"Energy Gel": -9}),
             }}
        out, fuel, targets = engine(S)
        assert mismatches(out, fuel, targets) == []
        assert out["legs"][3]["caffeineFlag"] == "50 mg short of the spike"

    def test_the_caffeine_cap_matches(self, engine, alpine_products):
        more = shelf(alpine_products, **{"Caffeine Tablet": 2})
        S = {"master": {"station_carbs_g": 0, "drink_mix_per_leg": 2,
                        "fluid_ml_per_hour": 450},
             "over": {},
             "nudge": {"4": more, "7": more,
                       "2": shelf(alpine_products, **{"Caffeine Tablet": 1})}}
        out, fuel, targets = engine(S)
        assert mismatches(out, fuel, targets) == []
        assert out["cap"] == fuel.caffeine_cap_flag() == \
            "450 mg, above the 400 mg cap"


class TestAPress:
    def test_a_dial_press_pins_the_leg_at_the_next_tick(self, engine):
        out, fuel, targets = engine(json.loads(json.dumps(REST)),
                                    [["credit", 3, None, 1]] * 2)
        assert out["presses"] == [True, True]
        assert out["S"]["over"]["3"] == {"credit": 20, "mix": None}
        assert mismatches(out, fuel, targets) == []

    def test_a_press_past_the_last_tick_changes_nothing(self, engine):
        """Leg 2 carries zero sachets at rest; the ticks stop at four."""
        out, fuel, targets = engine(json.loads(json.dumps(REST)),
                                    [["mix", 2, None, 1]] * 6)
        assert out["presses"] == [True, True, True, True, False, False]
        assert out["S"]["over"]["2"] == {"credit": None, "mix": 4}
        assert mismatches(out, fuel, targets) == []

    def test_the_mix_stepper_starts_from_what_the_leg_carries(self, engine):
        """Not from the master. Leg 1 carries two at a cap of two, so one
        press down is exactly one."""
        out, fuel, targets = engine(json.loads(json.dumps(REST)),
                                    [["mix", 1, None, -1]])
        assert out["S"]["over"]["1"] == {"credit": None, "mix": 1}
        assert mismatches(out, fuel, targets) == []

    def test_the_first_leg_has_no_credit_to_press(self, engine):
        out, _, _ = engine(json.loads(json.dumps(REST)),
                           [["credit", 1, None, 1]])
        assert out["presses"] == [False]
        assert out["S"]["over"] == {}

    def test_drink_mix_is_never_nudged(self, engine, alpine_products):
        k = [p.is_drink_mix for p in alpine_products].index(True)
        out, _, _ = engine(json.loads(json.dumps(REST)), [["nudge", 5, k, 1]])
        assert out["presses"] == [False]
        assert out["S"]["nudge"] == {}

    def test_a_nudge_stops_at_zero(self, engine, alpine_products):
        """Leg 1 carries two Energy Bars at rest: two presses land, seven do
        not, and the stored delta is the two that did."""
        k = [p.name for p in alpine_products].index("Energy Bar")
        out, fuel, targets = engine(json.loads(json.dumps(REST)),
                                    [["nudge", 1, k, -1]] * 9)
        assert out["presses"] == [True] * 2 + [False] * 7
        assert out["S"]["nudge"]["1"][k] == -2
        assert mismatches(out, fuel, targets) == []


class TestTheSavedFile:
    def test_the_page_writes_what_python_writes(self, engine, alpine_legs,
                                                alpine_products, tmp_path):
        """Read back, the page's file is the page's state; written again by
        Python, it is the same bytes."""
        S = {"master": {"station_carbs_g": 40, "drink_mix_per_leg": 2,
                        "fluid_ml_per_hour": 500},
             "over": {"1": {"credit": None, "mix": 4},
                      "3": {"credit": 80, "mix": None}},
             "nudge": {"4": shelf(alpine_products,
                                  **{"Savoury Bites, mini pack": -1})}}
        out, _, _ = engine(S, excluded=["Trekking poles", 'Bag "big", red'])
        path = tmp_path / "checkpoint.csv"
        path.write_text(out["text"], encoding="utf-8", newline="")
        cp = load_checkpoint(path)
        assert dumps(cp) == out["text"]
        assert leg_overrides(cp, alpine_legs, alpine_products) == overrides(S)
        assert cp.exclude_gear == ("Trekking poles", 'Bag "big", red')


def gear_payload(gear):
    """The kit list as `_retune_payload` hands it to the page."""
    return {"items": [
        {"name": i.name, "grams": i.grams, "carried": i.carried,
         "mandatory": i.mandatory} for i in gear]}


class TestThePackingList:
    def test_at_rest_the_page_writes_what_python_writes(self, engine,
                                                        alpine_gear):
        out, fuel, _ = engine(json.loads(json.dumps(REST)),
                              gear=gear_payload(alpine_gear))
        assert out["packing"] == packing_csv(fuel, alpine_gear)

    def test_hand_set_legs_and_left_kit_are_in_both(self, engine, alpine_gear,
                                                    alpine_products):
        """The export is only worth having if it is the plan on the screen:
        a pinned sachet count, a nudge and poles left at home all have to
        land in the file exactly as the next build would write it."""
        S = {"master": {"station_carbs_g": 40, "drink_mix_per_leg": 2,
                        "fluid_ml_per_hour": 500},
             "over": {"1": {"credit": None, "mix": 4}},
             "nudge": {"2": shelf(alpine_products,
                                  **{"Savoury Bites, mini pack": 2})}}
        out, fuel, _ = engine(S, excluded=["Trekking poles"],
                              gear=gear_payload(alpine_gear))
        assert out["packing"] == packing_csv(
            fuel, alpine_gear.excluding(["Trekking poles"]))
        assert "Poles" not in out["packing"]
