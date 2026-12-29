"""Tests of the dense robust MCS step of the radar definition (pyflextrkr/robustmcs_radar.py) with a synthetic PF statistics file."""
import numpy as np
import pytest
import xarray as xr

from pyflextrkr.robustmcs_radar import define_robust_mcs_radar
from pyflextrkr.robustmcs_rows import radar_mcs_periods

NT = 12
# Hours with an MCS PF of every track (True), and the hour of every time (hours without data are missing)
CASES = {"6 h": (range(2, 8), range(NT)), "5 h": (range(2, 7), range(NT)), "5 h + 1 h": ([0, 1, 2, 3, 4, 6], range(NT)),
         "5 h, a missing hour, 1 h": (range(6), [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12]), "all": (range(NT), range(NT))}
CONFIG = dict(mcspfstats_filebase="mcs_tracks_pf_", mcsrobust_filebase="mcs_tracks_robust_", startdate="a", enddate="b",
              mcs_pf_majoraxis_thresh=100, mcs_pf_durationthresh=6, mcs_pf_majoraxis_for_lifetime=20, mcs_pf_gap=1,
              tracks_dimname="tracks", times_dimname="times", pf_dimname="nmaxpf")


@pytest.fixture
def config(tmp_path):
    """PF statistics of the tracks of CASES, all 12 times long, with a PF of 100 km (the limit) or 20 km (the limit for the lifetime)."""
    n = len(CASES)
    major, base_time = np.full((n, NT, 2), 5.0), np.zeros((n, NT))
    # Loop over the tracks: the largest PF at every time (the last 2 times have none that counts for the lifetime)
    for i, (hours, times) in enumerate(CASES.values()):
        major[i, :NT - 2, 0] = 20.0
        major[i, list(hours), 0] = 100.0
        base_time[i] = 1.6e9 + 3600.0 * np.array(times)
    fill = {"_FillValue": -9999.0}
    three = lambda values: (("tracks", "times", "nmaxpf"), values, fill)
    ds = xr.Dataset({"track_duration": (("tracks",), np.full(n, NT)), "base_time": (("tracks", "times"), base_time),
                     "mcs_status": (("tracks", "times"), np.ones((n, NT), dtype=np.int32), {"_FillValue": np.int32(-9999)}),
                     "pf_area": three(major * 10), "pf_majoraxis": three(major), "pf_cc45area": three(np.full(major.shape, 50.0)),
                     "pf_sfarea": three(major * 5), "pf_corearea": three(major * 2), "pf_coremajoraxis": three(major + 1),
                     "pf_coreaspectratio": three(np.full(major.shape, 2.0))},
                    coords={"tracks": np.arange(n), "times": np.arange(NT), "nmaxpf": [0, 1]}, attrs={"time_resolution_hour": 1.0})
    ds.to_netcdf(tmp_path / "mcs_tracks_pf_a_b.nc", encoding={v: {"_FillValue": None} for v in ("track_duration", "base_time")})
    return dict(CONFIG, stats_outpath=f"{tmp_path}/")


@pytest.mark.parametrize("extra", [{}, {"mcs_lifecycle_thresh": 24}])
def test_the_step_runs_without_the_unused_keys_and_without_a_track_to_stage(config, extra):
    """The keys max_pf_majoraxis_thresh and mcs_lifecycle_thresh are optional; with no track to stage the stages are missing."""
    with xr.open_dataset(define_robust_mcs_radar(dict(config, **extra)), mask_and_scale=False) as out:
        # At least 6 h of consecutive hours: not 5 h, 5 h + 1 h, or 5 h and 1 h around a missing hour
        assert out.sizes["tracks"] == 2
        assert np.flatnonzero(out["pf_mcsstatus"][0] == 1).tolist() == list(range(2, 8)) and (out["pf_mcsstatus"][1] == 1).all()
        # PFs of exactly 20 km count for the lifetime
        assert out["pf_lifetime"].values.tolist() == [10, 12]
        stage = out["lifecycle_stage"].values
        assert (stage == -9999).all() if extra else (stage[1] > 0).any()


def test_the_rows_and_the_dense_step_find_the_same_periods():
    """The function of the row tables gives the same answer for the tracks of this test."""
    params = {k: CONFIG[k] for k in ("mcs_pf_majoraxis_thresh", "mcs_pf_durationthresh", "mcs_pf_gap")}
    is_mcs = {}
    for name, (hours, times) in CASES.items():
        major = np.full(NT, 20.0)
        major[list(hours)] = 100.0
        is_mcs[name] = bool(radar_mcs_periods(major, np.full(NT, 50.0), 1.0, params, steps=np.array(times)).any())
    assert is_mcs == {"6 h": True, "5 h": False, "5 h + 1 h": False, "5 h, a missing hour, 1 h": False, "all": True}
