"""Poster lookup: no real network calls, TMDB is replaced by a fake."""

import io
import json
import urllib.error

import pytest

from src import posters


def test_poster_url_builds_tmdb_address():
    assert posters.poster_url("/abc.jpg") == "https://image.tmdb.org/t/p/w342/abc.jpg"


@pytest.mark.parametrize("path", ["", None, float("nan"), "abc.jpg"])
def test_poster_url_is_empty_without_a_valid_path(path):
    assert posters.poster_url(path) == ""


def test_load_posters_keeps_only_movies_with_a_poster(tmp_path):
    path = tmp_path / "posters.csv"
    path.write_text("movieId,tmdbId,poster_path\n1,862,/toy.jpg\n2,8844,\n", encoding="utf-8")
    assert posters.load_posters(path) == {1: "/toy.jpg"}


def test_load_posters_is_empty_when_file_is_missing(tmp_path):
    assert posters.load_posters(tmp_path / "missing.csv") == {}


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def test_fetch_reads_poster_path(monkeypatch):
    seen = {}

    def fake_urlopen(request, timeout):
        seen["url"], seen["auth"] = request.full_url, request.get_header("Authorization")
        return FakeResponse(json.dumps({"poster_path": "/toy.jpg"}).encode())

    monkeypatch.setattr(posters.urllib.request, "urlopen", fake_urlopen)
    assert posters.fetch_poster_path(862, "short-key") == "/toy.jpg"
    assert seen["url"].endswith("/movie/862?api_key=short-key")
    # A long read-access token is sent in a header, not in the address
    assert posters.fetch_poster_path(862.0, "x" * 50) == "/toy.jpg"
    assert seen["url"].endswith("/movie/862") and seen["auth"] == "Bearer " + "x" * 50


def test_fetch_returns_empty_for_unknown_movie(monkeypatch):
    def not_found(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, None)

    monkeypatch.setattr(posters.urllib.request, "urlopen", not_found)
    assert posters.fetch_poster_path(1, "key") == ""


def test_fetch_stops_on_a_bad_key(monkeypatch):
    def unauthorized(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {}, None)

    monkeypatch.setattr(posters.urllib.request, "urlopen", unauthorized)
    with pytest.raises(SystemExit, match="refused the key"):
        posters.fetch_poster_path(1, "bad")
