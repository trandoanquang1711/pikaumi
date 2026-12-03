"""Offline unit tests for `pika convert-v21` (LeRobot v2.1 joint-action exporter)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from pikaumi.cli import main


def _write_synthetic_raw_episode(ep_dir: Path, n_steps: int = 12, fps: int = 30) -> None:
    for rel in (
        "localization/pose/pika_l",
        "localization/pose/pika_r",
        "gripper/encoder/pika_l",
        "gripper/encoder/pika_r",
        "camera/color/pikaFisheyeCamera_l",
        "camera/color/pikaFisheyeCamera_r",
    ):
        (ep_dir / rel).mkdir(parents=True, exist_ok=True)

    (ep_dir / "instructions.json").write_text(
        json.dumps({"instructions": ["pick up synthetic cube"]}), encoding="utf-8"
    )
    img = np.full((64, 80, 3), 120, dtype=np.uint8)
    for k in range(n_steps):
        ts = f"{1000.0 + k / float(fps):.6f}"
        # Keep poses comfortably inside Piper workspace around tabletop origin
        pl = {"x": -0.22, "y": 0.05 + 0.002 * k, "z": 0.16, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
        pr = {"x": 0.22, "y": 0.05 + 0.002 * k, "z": 0.16, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}
        (ep_dir / f"localization/pose/pika_l/{ts}.json").write_text(json.dumps(pl), encoding="utf-8")
        (ep_dir / f"localization/pose/pika_r/{ts}.json").write_text(json.dumps(pr), encoding="utf-8")
        (ep_dir / f"gripper/encoder/pika_l/{ts}.json").write_text(json.dumps({"distance": 0.05}), encoding="utf-8")
        (ep_dir / f"gripper/encoder/pika_r/{ts}.json").write_text(json.dumps({"distance": 0.06}), encoding="utf-8")
        cv2.imwrite(str(ep_dir / f"camera/color/pikaFisheyeCamera_l/{ts}.jpg"), img)
        cv2.imwrite(str(ep_dir / f"camera/color/pikaFisheyeCamera_r/{ts}.jpg"), img)


def test_convert_v21_cli_and_schema(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    pytest.importorskip("av")
    import pyarrow as pa
    import pyarrow.parquet as pq

    raw_root = tmp_path / "raw"
    _write_synthetic_raw_episode(raw_root / "episode0", n_steps=10)
    _write_synthetic_raw_episode(raw_root / "episode1", n_steps=10)

    out_dir = tmp_path / "v21_out"
    rc = main(
        [
            "convert-v21",
            str(raw_root),
            "--output-dir",
            str(out_dir),
            "--robot",
            "piper_pika",
            "--exclude",
            "1",
            "--min-segment-seconds",
            "0.2",
            "--workers",
            "1",
        ]
    )
    assert rc == 0

    info = json.loads((out_dir / "meta" / "info.json").read_text(encoding="utf-8"))
    assert info["codebase_version"] == "v2.1"
    assert info["total_episodes"] == 1
    assert info["total_videos"] == 2
    assert info["pika"]["excluded_raw_episodes"] == [1]

    pq_path = out_dir / "data" / "chunk-000" / "episode_000000.parquet"
    assert pq_path.is_file()
    tbl = pq.read_table(pq_path)
    assert b"huggingface" in (tbl.schema.metadata or {})
    assert pa.types.is_fixed_size_list(tbl.schema.field("observation.state").type)
    assert tbl.schema.field("observation.state").type.list_size == 14
    assert (out_dir / "videos" / "chunk-000" / "observation.images.left_wrist" / "episode_000000.mp4").is_file()
    assert (out_dir / "videos" / "chunk-000" / "observation.images.right_wrist" / "episode_000000.mp4").is_file()
    assert (out_dir / "meta" / "episodes_stats.jsonl").is_file()
    assert (out_dir / "meta" / "abs_action_norm_stats.json").is_file()
    assert (out_dir / "pika_source_reports.json").is_file()


def test_convert_v21_keeps_head_at_60hz_and_splits_camera_gaps(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    av = pytest.importorskip("av")
    raw = tmp_path / "raw"
    episode = raw / "episode0"
    _write_synthetic_raw_episode(episode, n_steps=24, fps=60)
    head = episode / "camera" / "color" / "headCamera"
    head.mkdir()
    for tick in (0, 2, 4, 6, 12, 14, 16, 18, 20, 22):
        ts = f"{1000.0 + tick / 60:.6f}"
        assert cv2.imwrite(str(head / f"{ts}.jpg"), np.full((48, 64, 3), tick * 10, dtype=np.uint8))

    out = tmp_path / "joint"
    assert main([
        "convert-v21", str(raw), "--output-dir", str(out), "--fps", "60",
        "--include-head", "--min-segment-seconds", "0.1", "--workers", "1",
    ]) == 0
    info = json.loads((out / "meta/info.json").read_text())
    report = json.loads((out / "pika_source_reports.json").read_text())
    head_key = "observation.images.head"
    assert info["total_episodes"] == 2 and info["total_videos"] == 6
    assert info["features"][head_key]["shape"] == [3, 48, 64]
    assert info["features"][head_key]["info"]["video.fps"] == 60
    previous_end = None
    for segment in report["episodes"]:
        idx, n = segment["episode_index"], segment["num_frames"]
        with np.load(out / segment["head_sync"]["timestamps_path"]) as stamps:
            times = stamps["timestamp_ns"]
            head_stamps = stamps["head_timestamp_ns"]
            assert len(times) == n
            assert np.all((times >= head_stamps) & (times - head_stamps <= 40_000_000))
            for camera in ("left_wrist", "right_wrist", "head"):
                assert np.all(np.diff(stamps[f"{camera}_timestamp_ns"]) >= 0)
            assert np.any(np.diff(head_stamps) == 0)
            if previous_end is not None:
                assert times[0] - previous_end > 40_000_000
            previous_end = times[-1]
        path = out / info["video_path"].format(episode_chunk=0, video_key=head_key, episode_index=idx)
        with av.open(path) as video:
            stream = video.streams.video[0]
            assert stream.average_rate == 60 and stream.frames == n


def test_convert_v21_failed_export_keeps_empty_destination(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    pytest.importorskip("av")
    raw = tmp_path / "raw"
    episode = raw / "episode0"
    _write_synthetic_raw_episode(episode, n_steps=10)
    wrist = episode / "camera/color/pikaFisheyeCamera_r"
    assert cv2.imwrite(str(sorted(wrist.glob("*.jpg"))[4]), np.zeros((48, 64, 3), dtype=np.uint8))

    out = tmp_path / "joint"
    out.mkdir()
    with pytest.raises(ValueError, match="resolution changed"):
        main([
            "convert-v21", str(raw), "--output-dir", str(out),
            "--min-segment-seconds", "0.2", "--workers", "1",
        ])
    assert not list(out.iterdir())
    assert not list(tmp_path.glob(".pika-export-*"))
