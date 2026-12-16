from pathlib import Path

import duckdb

from recsys.config import Config


def write_stats(cfg: Config) -> Path:
    lines = ["# Data statistics", "", "| Table | Rows |", "| --- | ---: |"]
    with duckdb.connect() as db:
        for name in ("businesses", "interactions", "users", "tips", "checkins"):
            db.read_parquet(str(cfg.data_dir / f"{name}.parquet")).create_view(name)
            count = db.execute(f"SELECT count(*) FROM {name}").fetchall()[0][0]
            lines.append(f"| {name} | {count} |")
        lines.extend(
            [
                "",
                "| Split | Reviews | Users | Businesses | Positive share | Min ts | Max ts |",
                "| --- | ---: | ---: | ---: | ---: | --- | --- |",
            ]
        )
        for split in ("train", "val", "test"):
            count, users, businesses, positive, minimum, maximum = db.execute(
                """SELECT count(*), count(DISTINCT user_id), count(DISTINCT business_id),
                          avg(CAST(stars >= ? AS DOUBLE)), min(ts), max(ts)
                   FROM interactions WHERE split = ?""",
                [cfg.positive_min_stars, split],
            ).fetchall()[0]
            if count == 0:
                raise ValueError(f"split {split} is empty")
            missing_timestamps = minimum is None or maximum is None
            if missing_timestamps:
                raise ValueError("Missing split timestamps")
            if split == "train":
                if maximum >= cfg.val_start:
                    raise ValueError("Train timestamps cross val_start")
            elif split == "val":
                if minimum < cfg.val_start:
                    raise ValueError("Validation timestamps precede val_start")
                if maximum >= cfg.test_start:
                    raise ValueError("Validation timestamps cross test_start")
            else:
                if minimum < cfg.test_start:
                    raise ValueError("Test timestamps precede test_start")
            lines.append(
                f"| {split} | {count} | {users} | {businesses} | "
                f"{positive or 0:.6f} | {minimum} | {maximum} |"
            )
        cold_users = db.execute("""
            SELECT coalesce(avg(CAST(user_id NOT IN (
                SELECT user_id FROM interactions WHERE split = 'train'
            ) AS DOUBLE)), 0)
            FROM (SELECT DISTINCT user_id FROM interactions WHERE split = 'test')
        """).fetchall()[0][0]
        cold_businesses = db.execute("""
            SELECT coalesce(avg(CAST(business_id NOT IN (
                SELECT business_id FROM interactions WHERE split = 'train'
            ) AS DOUBLE)), 0) FROM interactions WHERE split = 'test'
        """).fetchall()[0][0]
        lines.extend(
            [
                "",
                f"Share of test users with zero train reviews: {cold_users:.6f}",
                "",
                "Share of test reviews whose business has zero train reviews: "
                f"{cold_businesses:.6f}",
            ]
        )
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.reports_dir / "data_stats.md"
    path.write_text("\n".join(lines) + "\n")
    return path
