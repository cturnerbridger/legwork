"""Tests for GPX parsing and route geometry."""
import math
import textwrap

import numpy as np
import pytest

from legwork_ultra.route import Route, haversine

GPX_TEMPLATE = textwrap.dedent(
    """\
    <?xml version="1.0" encoding="utf-8"?>
    <gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1">
    <trk><name>test</name><trkseg>
    {points}
    </trkseg></trk></gpx>
    """
)


def write_gpx(tmp_path, points):
    body = "\n".join(
        f'<trkpt lat="{lat}" lon="{lon}"><ele>{ele}</ele></trkpt>'
        for lat, lon, ele in points
    )
    path = tmp_path / "test.gpx"
    path.write_text(GPX_TEMPLATE.format(points=body), encoding="utf-8")
    return path


class TestHaversine:
    def test_one_degree_of_latitude_is_about_111km(self):
        d = haversine(np.array([0.0]), np.array([0.0]), np.array([1.0]), np.array([0.0]))
        assert d[0] == pytest.approx(111_195, rel=1e-3)

    def test_identical_points_are_zero_distance(self):
        d = haversine(
            np.array([46.238]), np.array([10.401]),
            np.array([46.238]), np.array([10.401]),
        )
        assert d[0] == pytest.approx(0.0, abs=1e-9)

    def test_is_symmetric(self):
        a = (np.array([46.1]), np.array([10.1]))
        b = (np.array([46.3]), np.array([10.5]))
        assert haversine(*a, *b)[0] == pytest.approx(haversine(*b, *a)[0])


class TestRouteParsing:
    def test_reads_coordinates_and_elevation(self, tmp_path):
        p = write_gpx(tmp_path, [(46.0, 10.0, 1000.0), (46.001, 10.0, 1010.0)])
        r = Route.from_gpx(p, smooth_window=1)
        assert len(r) == 2
        assert r.lat[0] == pytest.approx(46.0)
        assert r.ele[1] == pytest.approx(1010.0)

    def test_cumulative_distance_starts_at_zero_and_increases(self, tmp_path):
        p = write_gpx(
            tmp_path,
            [(46.0, 10.0, 1000.0), (46.001, 10.0, 1000.0), (46.002, 10.0, 1000.0)],
        )
        r = Route.from_gpx(p, smooth_window=1)
        assert r.dist[0] == 0.0
        assert np.all(np.diff(r.dist) > 0)

    def test_ascent_and_descent_are_measured_separately(self, tmp_path):
        p = write_gpx(
            tmp_path,
            [(46.0, 10.0, 1000.0), (46.01, 10.0, 1100.0), (46.02, 10.0, 1050.0)],
        )
        r = Route.from_gpx(p, smooth_window=1)
        assert r.total_ascent == pytest.approx(100.0)
        assert r.total_descent == pytest.approx(50.0)

    def test_duplicate_points_are_dropped(self, tmp_path):
        """Zero-length steps would produce infinite gradients."""
        p = write_gpx(
            tmp_path,
            [(46.0, 10.0, 1000.0), (46.0, 10.0, 1000.0), (46.001, 10.0, 1010.0)],
        )
        r = Route.from_gpx(p, smooth_window=1)
        assert len(r) == 2
        assert np.all(np.isfinite(r.gradient))

    def test_rejects_a_track_with_too_few_points(self, tmp_path):
        p = write_gpx(tmp_path, [(46.0, 10.0, 1000.0)])
        with pytest.raises(ValueError, match="at least 2"):
            Route.from_gpx(p, smooth_window=1)

    def test_rejects_a_file_with_no_track_points(self, tmp_path):
        path = tmp_path / "empty.gpx"
        path.write_text(GPX_TEMPLATE.format(points=""), encoding="utf-8")
        with pytest.raises(ValueError, match="no track points"):
            Route.from_gpx(path, smooth_window=1)


class TestGradient:
    def test_flat_ground_has_zero_gradient(self, tmp_path):
        p = write_gpx(
            tmp_path, [(46.0, 10.0, 1000.0), (46.001, 10.0, 1000.0)]
        )
        r = Route.from_gpx(p, smooth_window=1)
        assert r.gradient[1] == pytest.approx(0.0, abs=1e-9)

    def test_first_gradient_is_zero_because_no_step_arrives_at_it(self, tmp_path):
        """gradient[i] describes the step ARRIVING at point i, so [0] is undefined."""
        p = write_gpx(tmp_path, [(46.0, 10.0, 1000.0), (46.001, 10.0, 1050.0)])
        r = Route.from_gpx(p, smooth_window=1)
        assert r.gradient[0] == 0.0

    def test_gradient_sign_follows_elevation_change(self, tmp_path):
        p = write_gpx(
            tmp_path,
            [(46.0, 10.0, 1000.0), (46.001, 10.0, 1050.0), (46.002, 10.0, 1000.0)],
        )
        r = Route.from_gpx(p, smooth_window=1)
        assert r.gradient[1] > 0
        assert r.gradient[2] < 0

    def test_gradient_magnitude_is_rise_over_run(self, tmp_path):
        """100m north is ~111.2m; a 11.12m rise over that is ~10%."""
        p = write_gpx(tmp_path, [(46.0, 10.0, 1000.0), (46.001, 10.0, 1011.12)])
        r = Route.from_gpx(p, smooth_window=1)
        assert r.gradient[1] == pytest.approx(0.10, rel=0.02)


class TestSmoothing:
    def test_smoothing_reduces_measured_ascent(self, tmp_path):
        """GPS noise inflates raw ascent; smoothing is what removes it."""
        pts = []
        for i in range(60):
            noise = 4.0 if i % 2 else -4.0
            pts.append((46.0 + i * 0.001, 10.0, 1000.0 + i + noise))
        p = write_gpx(tmp_path, pts)
        r = Route.from_gpx(p, smooth_window=11)
        assert r.total_ascent < r.total_ascent_raw
        assert r.total_ascent_raw > 100

    def test_smoothing_preserves_point_count(self, tmp_path):
        pts = [(46.0 + i * 0.001, 10.0, 1000.0 + i) for i in range(50)]
        p = write_gpx(tmp_path, pts)
        r = Route.from_gpx(p, smooth_window=11)
        assert len(r.ele) == len(r.lat) == len(r.dist) == 50

    def test_window_of_one_is_a_no_op(self, tmp_path):
        pts = [(46.0 + i * 0.001, 10.0, 1000.0 + (i % 3) * 10) for i in range(20)]
        p = write_gpx(tmp_path, pts)
        r = Route.from_gpx(p, smooth_window=1)
        assert r.total_ascent == pytest.approx(r.total_ascent_raw)


class TestAlpineCourse:
    """Guards against regressions on the synthetic alpine GPX."""

    def test_measured_course_matches_expected_envelope(self, alpine_route):
        """Smoothed ascent stays well below raw ascent on a noisy track."""
        assert alpine_route.total_distance / 1000 == pytest.approx(96.0, abs=0.5)
        assert 5500 < alpine_route.total_ascent < alpine_route.total_ascent_raw
        assert alpine_route.total_ascent_raw - alpine_route.total_ascent > 500
        assert alpine_route.ele.min() == pytest.approx(912, abs=40)
        assert alpine_route.ele.max() == pytest.approx(2780, abs=40)

    def test_course_is_a_loop(self, alpine_route):
        gap = haversine(
            np.array([alpine_route.lat[0]]), np.array([alpine_route.lon[0]]),
            np.array([alpine_route.lat[-1]]), np.array([alpine_route.lon[-1]]),
        )[0]
        assert gap < 50

    def test_ascent_and_descent_balance_on_a_loop(self, alpine_route):
        assert alpine_route.total_ascent == pytest.approx(
            alpine_route.total_descent, rel=0.02
        )


class TestResampling:
    """Resampling is what makes gradient-sensitive models usable at all."""

    def test_spacing_is_the_requested_interval(self, alpine_route):
        rs = alpine_route.resample(100.0)
        assert np.allclose(rs.step[1:-1], 100.0)

    def test_total_distance_is_preserved_exactly(self, alpine_route):
        """Chording across bends would shrink the course; it must not."""
        rs = alpine_route.resample(100.0)
        assert rs.dist[-1] == pytest.approx(alpine_route.total_distance)

    def test_finish_lands_on_the_course_distance(self, alpine_route):
        for interval in (25.0, 100.0, 500.0):
            assert alpine_route.resample(interval).dist[-1] == pytest.approx(
                alpine_route.total_distance
            )

    def test_gradients_become_physically_plausible(self, alpine_route):
        """The raw track reaches 15,600%; resampled must be believable."""
        assert np.abs(alpine_route.gradient).max() > 10
        assert np.abs(alpine_route.resample(100.0).gradient).max() < 1.0

    def test_elevation_range_is_preserved(self, alpine_route):
        rs = alpine_route.resample(100.0)
        assert rs.ele.min() == pytest.approx(alpine_route.ele.min(), abs=20)
        assert rs.ele.max() == pytest.approx(alpine_route.ele.max(), abs=20)

    def test_rejects_a_non_positive_interval(self, alpine_route):
        with pytest.raises(ValueError, match="positive"):
            alpine_route.resample(0.0)
