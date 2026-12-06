# Sample Race Configuration

A complete `race.toml` setup that runs as shipped:

```bash
legwork
```

Or launch the interactive dial server:

```bash
legwork serve
```

Everything here is made up. `course.gpx` is a synthetic 96 km loop with about 6,600 m of climbing, drawn from a formula rather than any real race, and `windguru_forecast.md` is a sample forecast for a made-up point near it. Neither describes a real place or day.

To plan your own race from this folder:

1. Replace `course.gpx` with your race's GPX track, from its website or exported from Strava, Garmin Connect, CalTopo or Plotaroute.
2. Edit `start`, `hours`, `tz` and `stations.csv` to match that race. Check the stations' `Fri`/`Sat` cut-offs against the start day.
3. Replace `windguru_forecast.md` with your own forecast paste, or remove the `weather` line from `race.toml`. The table format is in the main README.
4. Edit `nutrition.csv` and `gear.csv` to what you will actually carry.
