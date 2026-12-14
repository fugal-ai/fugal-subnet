"""v0.13.0, operational: a node that would build the stored v5 pool first downloads its
public copy (config.POOL_V5_URL) and keeps it only when it verifies against the pinned
manifests exactly as a built pool does; anything else is discarded and the pool is built."""
from __future__ import annotations

import gzip
import json

import pytest

from fugal_subnet import config
from fugal_subnet.benchmarks import arena_sets as A
from fugal_subnet.benchmarks import loader
from tests.test_pool_v5_2 import B52, _big_pool


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Manifests pinned to a small stored pool (as tests/test_pool_v5_2.py's `pinned`), no
    pool file at the default path, and a build that records that it ran."""
    stored, _cap = _big_pool()
    real_w = A.weights_ppm()
    monkeypatch.setattr(A, "weights_ppm", lambda: real_w)
    v51 = A.view_v5_1(stored)
    for name, view in (("manifest_v5_1", v51), ("manifest", A.view_v5(v51)),
                       ("manifest_v5_2", A.view_v5_2(stored))):
        m = {"n_questions": len(view), "content_hash": A.content_hash(view)}
        monkeypatch.setattr(A, name, lambda m=m: m)
    for var in ("FUGAL_BENCHMARK_POOL_V5", "FUGAL_POOL_FILE_V5", "FUGAL_POOL_CACHE_V5"):
        monkeypatch.delenv(var, raising=False)
    default = tmp_path / "data" / "pool_v5.json.gz"
    monkeypatch.setattr(loader, "DEFAULT_POOL_FILE_V5", str(default))
    monkeypatch.setattr(loader, "load_all_v3", lambda strict=True: [])
    built = []

    def build(fx, v3, report=None, era=None):
        built.append(era)
        return json.loads(json.dumps(stored)), {}, {}
    monkeypatch.setattr(A, "build_pool", build)
    return {"stored": stored, "default": default, "built": built, "dir": tmp_path}


def _serve(tmp_path, monkeypatch, pool=None, raw: bytes | None = None) -> str:
    """Put `pool` (gzipped JSON) or `raw` bytes at a file:// URL named like the release
    object (pool_v5_stored-{content_hash}.json.gz) and point config.POOL_V5_URL at it."""
    site = tmp_path / "site"
    site.mkdir(exist_ok=True)
    name = f"pool_v5_stored-{A.manifest_v5_2()['content_hash']}.json.gz"
    if raw is None:
        raw = gzip.compress(json.dumps(pool).encode("utf-8"), mtime=0)
    (site / name).write_bytes(raw)
    monkeypatch.setattr(config, "POOL_V5_URL",
                        f"file://{site}/pool_v5_stored-{{content_hash}}.json.gz")
    return name


def _no_temp_left(folder) -> bool:
    return not [p for p in folder.iterdir() if p.name.startswith(".pool-v5-")]


def test_the_url_names_the_pinned_v5_2_content_hash(monkeypatch):
    monkeypatch.setattr(config, "POOL_V5_URL", "https://x.example/pools/p-{content_hash}.gz")
    assert loader.pool_url_v5() == (f"https://x.example/pools/p-"
                                    f"{A.manifest_v5_2()['content_hash']}.gz")
    monkeypatch.setattr(config, "POOL_V5_URL", "")
    assert loader.pool_url_v5() == ""


@pytest.mark.parametrize("v52", [None, B52])
def test_a_good_download_is_kept_and_nothing_is_built(world, tmp_path, monkeypatch, v52):
    _serve(tmp_path, monkeypatch, world["stored"])
    got = loader.load_all_v5(v52_block=v52)
    want = world["stored"] if v52 is not None else A.view_v5_1(world["stored"])
    assert got == json.loads(json.dumps(want))
    assert world["built"] == []
    assert world["default"].is_file() and _no_temp_left(world["default"].parent)
    # the next start reads the kept file (verified again), still without a build
    assert loader.load_all_v5(v52_block=v52) == got and world["built"] == []


def test_a_download_with_other_content_is_discarded_and_the_pool_built(world, tmp_path,
                                                                        monkeypatch):
    wrong = json.loads(json.dumps(world["stored"]))
    wrong[0]["gold"] = "not the gold"
    _serve(tmp_path, monkeypatch, wrong)
    assert loader.load_all_v5(v52_block=B52) == world["stored"]
    assert world["built"] == [A.POOL_STORED]
    assert _no_temp_left(world["default"].parent)
    # the BUILT pool is what is kept at the default path, never the download
    assert loader._read_pool_file(str(world["default"])) == world["stored"]


def test_a_download_whose_rows_were_edited_is_discarded(world, tmp_path, monkeypatch):
    edited = json.loads(json.dumps(world["stored"]))
    edited[0]["metadata"]["row"]["question"] = "Who 0? (edited)"     # route_text kept
    _serve(tmp_path, monkeypatch, edited)
    assert loader.load_all_v5(v52_block=B52) == world["stored"]
    assert world["built"] == [A.POOL_STORED]


def test_a_v5_1_pool_without_rows_is_not_taken_for_the_stored_pool(world, tmp_path, monkeypatch):
    _serve(tmp_path, monkeypatch, A.view_v5_1(world["stored"]))
    assert loader.load_all_v5(v52_block=None) == A.view_v5_1(world["stored"])
    assert world["built"] == [A.POOL_STORED]
    assert A.has_rows(loader._read_pool_file(str(world["default"])))


# mtime=0: gzip.compress stamps the current time into its output, and these bytes are the
# test ids, so two xdist workers collecting in different seconds disagreed on the test list.
@pytest.mark.parametrize("raw", [b"", b"not gzip at all", gzip.compress(b"{\"a\": 1}", mtime=0),
                                 gzip.compress(b"[1, 2", mtime=0)])
def test_corrupt_bytes_are_discarded_and_the_pool_built(world, tmp_path, monkeypatch, raw):
    _serve(tmp_path, monkeypatch, raw=raw)
    assert loader.load_all_v5(v52_block=B52) == world["stored"]
    assert world["built"] == [A.POOL_STORED]
    assert _no_temp_left(world["default"].parent)
    assert loader._read_pool_file(str(world["default"])) == world["stored"]


def test_no_network_or_no_object_is_todays_build(world, tmp_path, monkeypatch):
    for n, url in enumerate((f"file://{tmp_path}/absent/pool_v5_stored-{{content_hash}}.json.gz",
                             "http://127.0.0.1:9/pool.json.gz",        # connection refused
                             ""), start=1):                            # off
        monkeypatch.setattr(config, "POOL_V5_URL", url)
        if world["default"].exists():
            world["default"].unlink()
        assert loader.load_all_v5(v52_block=B52) == world["stored"]
        assert world["built"] == [A.POOL_STORED] * n


def test_a_built_stored_pool_is_kept_so_the_next_start_builds_nothing(world, monkeypatch):
    assert loader.load_all_v5(v52_block=B52) == world["stored"]
    assert loader.load_all_v5(v52_block=B52) == world["stored"]
    assert loader.load_all_v5(v52_block=None) == A.view_v5_1(world["stored"])
    assert world["built"] == [A.POOL_STORED]


def test_a_v5_1_file_moved_aside_for_v5_2_is_replaced_by_the_download(world, tmp_path,
                                                                     monkeypatch):
    default = world["default"]
    default.parent.mkdir(parents=True, exist_ok=True)
    default.write_bytes(gzip.compress(json.dumps(A.view_v5_1(world["stored"])).encode()))
    _serve(tmp_path, monkeypatch, world["stored"])
    assert loader.load_all_v5(v52_block=B52) == world["stored"]
    assert world["built"] == []
    assert (default.parent / "pool_v5.pre-v52.json.gz").is_file()
    assert A.has_rows(loader._read_pool_file(str(default)))


def test_with_a_cache_the_download_goes_to_the_cache(world, tmp_path, monkeypatch):
    cache = tmp_path / "td" / "pool_cache_v5.json.gz"
    monkeypatch.setenv("FUGAL_POOL_CACHE_V5", str(cache))
    _serve(tmp_path, monkeypatch, world["stored"])
    assert loader.load_all_v5(v52_block=B52) == world["stored"]
    assert world["built"] == [] and cache.is_file() and not world["default"].exists()


def test_the_env_variable_is_classified_operational():
    assert "FUGAL_POOL_URL_V5" in config.OPERATIONAL_ENV_VARS_V5
