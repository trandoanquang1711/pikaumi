"""Unit tests for raw QA, direction reversal detection, curation, merging, and `umi-delta` export (Task 5)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pikaumi.cli import main
from pikaumi.dataset import (
    analyze_dataset_direction,
    curate_dataset,
    extract_episode_tcp_targets,
    generate_synthetic_bimanual_dataset,
    merge_datasets,
    validate_dataset,
)
from pikaumi.robots.utils import pose7_to_mat


def test_validate_direction_curate_and_merge(tmp_path: Path) -> None:
    # Build dataset with 3 good episodes + 1 reversed episode (ep 3) + 1 tracking-dropout episode (ep 4)
    raw_dir = generate_synthetic_bimanual_dataset(
        tmp_path / "raw_mixed",
        num_episodes=3,
        frames_per_episode=45,
        include_reversed_episode=True,
        include_bad_tracking_episode=True,
    )

    q_rep = validate_dataset(raw_dir)
    assert q_rep["num_episodes"] == 5
    assert q_rep["num_rejected"] == 1
    assert q_rep["episodes"][4]["passed"] is False

    d_rep = analyze_dataset_direction(raw_dir)
    assert 3 in d_rep["flagged_reversed_episodes"]
    assert 0 not in d_rep["flagged_reversed_episodes"]

    curated_dir = tmp_path / "curated"
    man = curate_dataset(raw_dir, curated_dir)
    assert man["kept_episodes"] == 3
    assert len(man["dropped_episodes"]) == 2

    # Merge two clean datasets
    merged_dir = tmp_path / "merged"
    prov = merge_datasets([curated_dir, curated_dir], merged_dir, task="fold towel merged")
    assert prov["num_episodes"] == 6


def test_umi_delta_exports_table_tcp_state_and_local_delta(tmp_path: Path) -> None:
    raw_dir = generate_synthetic_bimanual_dataset(
        tmp_path / "raw_clean",
        num_episodes=4,
        frames_per_episode=30,
    )
    raw_info_path = raw_dir / "meta" / "info.json"
    raw_info = json.loads(raw_info_path.read_text(encoding="utf-8"))
    raw_info["calibration"]["T_table_vive"] = [
        0.12, -0.08, 0.05, *Rotation.from_euler("z", 0.4).as_quat().tolist()
    ]
    raw_info_path.write_text(json.dumps(raw_info), encoding="utf-8")
    umi_dir = tmp_path / "umi_delta_out"
    rc = main(["convert", str(raw_dir), "--output-dir", str(umi_dir), "--format", "umi-delta"])
    assert rc == 0

    info = json.loads((umi_dir / "meta" / "info.json").read_text(encoding="utf-8"))
    assert info["state_layout"] == "dual_tcp_table_xyz_rotvec_width"
    assert info["features"]["observation.state"]["shape"] == [14]
    assert info["features"]["action"]["shape"] == [14]
    with pytest.raises(FileExistsError, match="new or empty"):
        main(["convert", str(raw_dir), "--output-dir", str(umi_dir), "--format", "umi-delta"])

    reports = json.loads((umi_dir / "meta" / "pika_source_reports.json").read_text(encoding="utf-8"))
    flags = reports["mandatory_trainer_flags"]
    assert flags["policy.use_delta_action"] is False
    assert flags["use_corr_state"] is False
    assert flags["drop_n_last_frames"] == 49
    assert set(reports["train_raw_episodes"]).isdisjoint(set(reports["val_raw_episodes"]))

    # Verify exact mathematical identity: integrating TCP-local action delta at t recovers TCP at t+1!
    tcp_by_side, widths_by_side, _ = extract_episode_tcp_targets(raw_dir, 0)
    with np.load(umi_dir / "data" / "episode_000000.npz") as z:
        state_14d = z["observation_state"]
        action_14d = z["action"]

    assert state_14d.shape == (29, 14)
    assert action_14d.shape == (29, 14)

    parquet_path = umi_dir / "data" / "chunk-000" / "episode_000000.parquet"
    if parquet_path.is_file():
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pq.read_table(parquet_path)
        for col, expected in (("observation.state", state_14d), ("action", action_14d)):
            values = table[col].combine_chunks()
            assert values.type == pa.list_(pa.float32(), 14)
            np.testing.assert_array_equal(values.values.to_numpy().reshape(-1, 14), expected)

    for t in range(29):
        T_l_t = pose7_to_mat(tcp_by_side["left"][t])
        T_r_t = pose7_to_mat(tcp_by_side["right"][t])
        for side, offset, transform in (("left", 0, T_l_t), ("right", 7, T_r_t)):
            xyz, rotvec, width = (
                state_14d[t, offset : offset + 3],
                state_14d[t, offset + 3 : offset + 6],
                state_14d[t, offset + 6],
            )
            np.testing.assert_allclose(xyz, transform[:3, 3], atol=1e-6)
            np.testing.assert_allclose(Rotation.from_rotvec(rotvec).as_matrix(), transform[:3, :3], atol=1e-6)
            assert np.isclose(width, widths_by_side[side][t], atol=1e-6)

        # Left local delta integration
        T_delta_l = np.eye(4)
        T_delta_l[:3, 3] = action_14d[t, 0:3]
        T_delta_l[:3, :3] = Rotation.from_rotvec(action_14d[t, 3:6]).as_matrix()
        T_l_next_pred = T_l_t @ T_delta_l
        assert np.allclose(T_l_next_pred, pose7_to_mat(tcp_by_side["left"][t + 1]), atol=1e-5)
        assert np.isclose(action_14d[t, 6], widths_by_side["left"][t + 1], atol=1e-6)

        # Right local delta integration
        T_delta_r = np.eye(4)
        T_delta_r[:3, 3] = action_14d[t, 7:10]
        T_delta_r[:3, :3] = Rotation.from_rotvec(action_14d[t, 10:13]).as_matrix()
        T_r_next_pred = T_r_t @ T_delta_r
        assert np.allclose(T_r_next_pred, pose7_to_mat(tcp_by_side["right"][t + 1]), atol=1e-5)
        assert np.isclose(action_14d[t, 13], widths_by_side["right"][t + 1], atol=1e-6)
