"""`legwork serve`: the Apply button's round trip, without a build.

`cli.main` is replaced by a stand-in that records its arguments and writes three
small files, so these tests exercise the server and never the 10-second build.
"""
import http.client
import json
import threading
from http.server import ThreadingHTTPServer

import pytest

from legwork_ultra import serve


class FakeBuild:
    """Stands in for `cli.main`: writes the three outputs, or refuses."""

    def __init__(self, out):
        self.out = out
        self.calls = []
        self.refuse = False

    def __call__(self, argv):
        self.calls.append(list(argv))
        if self.refuse:
            raise SystemExit("error: checkpoint.csv line 2: no such leg")
        self.out.write_text("<html><head><title>r</title></head></html>",
                            encoding="utf-8")
        self.out.with_name(self.out.stem + "-mobile.html").write_text(
            "cards", encoding="utf-8")
        self.out.with_name(self.out.stem + "-packing.csv").write_text(
            "section\n", encoding="utf-8")
        print("Report: built")
        return 0


@pytest.fixture
def fake(tmp_path, monkeypatch):
    f = FakeBuild(tmp_path / "r.html")
    monkeypatch.setattr(serve.cli, "main", f)
    return f


@pytest.fixture
def builder(tmp_path, fake):
    return serve.Builder(
        ["--hours", "22", "--out", str(fake.out), "--quiet",
         "--checkpoint", "old.csv"],
        tmp_path / "checkpoint.csv")


class TestTheBuilder:
    def test_it_owns_the_checkpoint_and_the_output(self, builder):
        """The page's dials are the checkpoint now; a stale one on the command
        line would be layered underneath and quietly win nothing."""
        assert "--checkpoint" not in builder.base
        assert "--quiet" not in builder.base
        assert builder.base[:2] == ["--hours", "22"]

    def test_the_first_build_has_no_checkpoint_when_none_exists(
            self, builder, fake):
        builder.build()
        assert "--checkpoint" not in fake.calls[-1]

    def test_apply_writes_the_checkpoint_and_builds_from_it(
            self, builder, fake):
        summary = builder.apply("key,value\nstation_carbs_g,20\n")
        assert builder.checkpoint.read_text(encoding="utf-8").endswith(
            "station_carbs_g,20\n")
        args = fake.calls[-1]
        assert args[args.index("--checkpoint") + 1] == str(builder.checkpoint)
        assert "Report: built" in summary

    def test_a_refused_apply_puts_the_previous_checkpoint_back(
            self, builder, fake):
        """Otherwise one bad press strands every later build on a file the CLI
        will not read."""
        builder.checkpoint.write_text("key,value\nfluid_ml_per_hour,500\n",
                                      encoding="utf-8")
        fake.refuse = True
        with pytest.raises(ValueError, match="no such leg"):
            builder.apply("key,value\nstation_carbs_g.99,20\n")
        assert builder.checkpoint.read_text(encoding="utf-8") == (
            "key,value\nfluid_ml_per_hour,500\n")

    def test_a_refused_first_apply_leaves_no_checkpoint(self, builder, fake):
        fake.refuse = True
        with pytest.raises(ValueError):
            builder.apply("key,value\nstation_carbs_g.99,20\n")
        assert not builder.checkpoint.exists()


@pytest.fixture
def server(builder):
    builder.build()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), serve.handler(builder))
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()


def request(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request(method, path, body=body, headers=headers or {})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, r.getheader("Content-Type"), data


class TestTheServer:
    def test_the_report_is_marked_as_it_is_sent(self, server, fake):
        status, kind, body = request(server, "GET", "/")
        assert status == 200 and kind.startswith("text/html")
        assert serve.MARKER.encode() in body

    def test_the_file_on_disk_is_never_marked(self, server, fake):
        """So the report opened offline never shows Apply or fetches."""
        request(server, "GET", "/")
        assert serve.MARKER not in fake.out.read_text(encoding="utf-8")

    def test_the_cards_and_packing_list_are_served(self, server):
        assert request(server, "GET", "/mobile")[2] == b"cards"
        status, kind, _ = request(server, "GET", "/packing.csv")
        assert status == 200 and kind.startswith("text/csv")

    def test_apply_rebuilds_and_says_so(self, server, builder, fake):
        before = len(fake.calls)
        status, _, body = request(server, "POST", "/apply",
                                  b"key,value\nstation_carbs_g,20\n")
        assert status == 200
        assert json.loads(body)["ok"] is True
        assert len(fake.calls) == before + 1
        assert builder.checkpoint.exists()

    def test_a_refused_apply_returns_the_cli_error(self, server, fake):
        fake.refuse = True
        status, _, body = request(server, "POST", "/apply",
                                  b"key,value\nstation_carbs_g.99,20\n")
        assert status == 400
        reply = json.loads(body)
        assert reply["ok"] is False and "no such leg" in reply["error"]

    def test_an_empty_post_is_refused_without_a_build(self, server, fake):
        before = len(fake.calls)
        status, _, _ = request(server, "POST", "/apply", b"")
        assert status == 400
        assert len(fake.calls) == before

    def test_a_length_that_is_not_a_number_is_refused_without_a_build(
            self, server, builder, fake):
        """It used to raise in the handler, which drops the connection with
        no reply at all. No body is sent, so the 400 has to come back before
        anything is read."""
        before = len(fake.calls)
        status, kind, body = request(server, "POST", "/apply", None,
                                     {"Content-Length": "abc"})
        assert status == 400 and kind == "application/json"
        assert json.loads(body)["ok"] is False
        assert len(fake.calls) == before
        assert not builder.checkpoint.exists()

    def test_a_body_that_is_not_utf8_is_refused_without_a_build(
            self, server, builder, fake):
        before = len(fake.calls)
        status, _, body = request(server, "POST", "/apply",
                                  b"\xff\xfekey,value\n")
        assert status == 400
        assert "UTF-8" in json.loads(body)["error"]
        assert len(fake.calls) == before
        assert not builder.checkpoint.exists()

    def test_anything_else_is_not_found(self, server):
        assert request(server, "GET", "/etc/passwd")[0] == 404
        assert request(server, "POST", "/", b"x")[0] == 404


class TestOnlyThisMachine:
    """Binding to 127.0.0.1 is not enough on its own. Any page open in the
    browser can post to localhost without a preflight, and a site whose name
    is re-pointed at 127.0.0.1 can read what comes back."""

    CHECKPOINT = b"key,value\nstation_carbs_g,20\n"

    @pytest.mark.parametrize("origin", ["https://evil.example", "null"])
    def test_a_post_from_another_site_is_refused_without_a_build(
            self, server, builder, fake, origin):
        before = len(fake.calls)
        status, _, _ = request(server, "POST", "/apply", self.CHECKPOINT,
                               {"Origin": origin})
        assert status == 403
        assert len(fake.calls) == before
        assert not builder.checkpoint.exists()

    @pytest.mark.parametrize("host", ["127.0.0.1", "localhost"])
    def test_the_pages_own_post_is_accepted(self, server, host):
        status, _, _ = request(server, "POST", "/apply", self.CHECKPOINT,
                               {"Origin": "http://{}:{}".format(host, server)})
        assert status == 200

    @pytest.mark.parametrize("method,path,body", [
        ("GET", "/", None), ("GET", "/mobile", None),
        ("POST", "/apply", CHECKPOINT)])
    def test_a_foreign_host_name_is_refused(self, server, fake, method,
                                            path, body):
        before = len(fake.calls)
        status, _, data = request(server, method, path, body,
                                  {"Host": "evil.example:{}".format(server)})
        assert status == 403
        assert b"cards" not in data
        assert len(fake.calls) == before

    def test_localhost_by_name_is_served(self, server):
        status, _, _ = request(server, "GET", "/",
                               headers={"Host": "localhost:{}".format(server)})
        assert status == 200


class _Stop(Exception):
    pass


def test_serve_forwards_fatigue_to_the_build(tmp_path, fake, monkeypatch):
    """`serve` owns --port, --checkpoint and --no-browser and passes every
    other argument to the build, so --fatigue needs no code of its own. This is
    the test that says so."""

    def stop(*args, **kwargs):
        raise _Stop

    monkeypatch.setattr(serve.http.server, "ThreadingHTTPServer", stop)
    with pytest.raises(_Stop):
        serve.main(["--fatigue", "35", "--out", str(fake.out),
                    "--checkpoint", str(tmp_path / "cp.csv"),
                    "--no-browser"])
    call = fake.calls[0]
    assert call[call.index("--fatigue") + 1] == "35"

