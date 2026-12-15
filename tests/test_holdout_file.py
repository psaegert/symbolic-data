"""A string `holdout_pools` names a holdout file: the pool list (and its cache) kept out of a shared catalog config.

Registration itself is covered elsewhere; here a recording stand-in replaces it, so each test checks only which
pools and which cache directory reach the catalog.
"""
import os
import warnings

import pytest
import yaml

from symbolic_data.generative import LampleChartonCatalog, read_holdout_file

TEST_CONFIG = os.path.join(os.path.dirname(__file__), "..", "configs", "test", "catalog_train.yaml")


@pytest.fixture
def recorded(monkeypatch):
    """The pools registered and the cache directory asked for, without registering anything."""
    seen = {"pools": [], "cache": []}

    def register(self, pool):
        seen["pools"].append(pool)
        self.holdout_pools.append(pool)

    def cache_path(self, pools, cache_dir):
        seen["cache"].append(cache_dir)
        return None

    monkeypatch.setattr(LampleChartonCatalog, "register_holdout_pool", register)
    monkeypatch.setattr(LampleChartonCatalog, "_holdout_cache_path", cache_path)
    return seen


def write_yaml(path, content):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(content, handle)
    return str(path)


def catalog_config(directory, holdout_pools, **extra):
    with open(TEST_CONFIG, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config.update(holdout_pools=holdout_pools, **extra)
    return write_yaml(os.path.join(directory, "catalog_train.yaml"), config)


def build(config):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LampleChartonCatalog.from_config(config)


@pytest.mark.parametrize("name", ["./holdout.local.yaml", "holdout.local.yaml"])
def test_string_names_a_file_beside_the_config(tmp_path, monkeypatch, recorded, name):
    configs = tmp_path / "configs"
    write_yaml(configs / "holdout.local.yaml",
               {"holdout_pools": ["fastsrb", "./pools/mine.yaml", "../shared/theirs.yaml"], "holdout_cache": "./cache"})
    config = catalog_config(configs, name)
    os.makedirs(tmp_path / "elsewhere")
    monkeypatch.chdir(tmp_path / "elsewhere")    # the working directory plays no part

    catalog = build(config)

    expected = ["fastsrb", str(configs / "pools" / "mine.yaml"), str(tmp_path / "shared" / "theirs.yaml")]
    assert recorded["pools"] == expected
    assert catalog.holdout_pools == expected
    assert recorded["cache"] == [str(configs / "cache")]


def test_a_relative_config_path_resolves_the_same(tmp_path, monkeypatch, recorded):
    configs = tmp_path / "configs"
    write_yaml(configs / "holdout.local.yaml", {"holdout_pools": ["./pools/mine.yaml"]})
    catalog_config(configs, "./holdout.local.yaml")
    monkeypatch.chdir(tmp_path)

    build(os.path.join("configs", "catalog_train.yaml"))

    assert recorded["pools"] == [str(configs / "pools" / "mine.yaml")]
    assert recorded["cache"] == [None]


def test_a_list_is_taken_as_written(tmp_path, recorded):
    config = catalog_config(tmp_path, ["fastsrb", "feynman"], holdout_cache="/somewhere/cache")

    build(config)

    assert recorded["pools"] == ["fastsrb", "feynman"]
    assert recorded["cache"] == ["/somewhere/cache"]


def test_a_missing_file_stops_the_build(tmp_path, recorded):
    config = catalog_config(tmp_path, "./holdout.local.yaml")

    with pytest.raises(FileNotFoundError, match="holdout.local.yaml"):
        build(config)
    assert recorded["pools"] == []


def test_a_string_that_is_not_a_yaml_file_is_refused(tmp_path, recorded):
    config = catalog_config(tmp_path, "fastsrb")

    with pytest.raises(ValueError, match="names a holdout file"):
        build(config)


@pytest.mark.parametrize("content, message", [
    (["fastsrb"], "mapping with a list"),
    ({"holdout_pools": "fastsrb"}, "mapping with a list"),
    ({"pools": ["fastsrb"]}, "mapping with a list"),
    ({"holdout_pools": ["fastsrb"], "holdout_family": "precise"}, "unknown keys"),
])
def test_a_malformed_file_is_refused(tmp_path, content, message):
    path = write_yaml(tmp_path / "holdout.local.yaml", content)

    with pytest.raises(ValueError, match=message):
        read_holdout_file(path)


def test_the_cache_is_named_in_one_place(tmp_path):
    path = write_yaml(tmp_path / "holdout.local.yaml", {"holdout_pools": ["fastsrb"], "holdout_cache": "./cache"})

    assert read_holdout_file(path, holdout_cache=str(tmp_path / "cache")) == (["fastsrb"], str(tmp_path / "cache"))
    with pytest.raises(ValueError, match="name it in one place"):
        read_holdout_file(path, holdout_cache=str(tmp_path / "other"))


def test_the_constructor_refuses_a_string():
    with pytest.raises(TypeError, match="takes a list"):
        LampleChartonCatalog(simplipy_engine=None, sample_strategy={}, literal_prior={}, variables=[],
                             holdout_pools="holdout.local.yaml")
