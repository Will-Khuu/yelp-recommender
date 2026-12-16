from pathlib import Path

import duckdb

from recsys.config import Config
from recsys.data.metros import MAX_METRO_KM, METRO_CENTERS

BUSINESS_COLUMNS = [
    "business_id",
    "name",
    "city",
    "state",
    "metro",
    "latitude",
    "longitude",
    "categories",
    "attributes",
]
INTERACTION_COLUMNS = ["user_id", "business_id", "stars", "ts", "split"]
USER_COLUMNS = ["user_id", "yelping_since", "elite_years"]
TIP_COLUMNS = ["user_id", "business_id", "ts", "compliment_count"]
CHECKIN_COLUMNS = ["business_id", "ts"]


def _literal(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def ingest(cfg: Config) -> None:
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as db:

        def raw(kind: str, columns: dict[str, str]) -> str:
            path = cfg.raw_dir / f"yelp_academic_dataset_{kind}.json"
            schema = ", ".join(f"{_literal(k)}: {_literal(v)}" for k, v in columns.items())
            return f"read_json({_literal(path)}, format='newline_delimited', columns={{{schema}}})"

        def write(name: str, columns: list[str], query: str) -> None:
            db.execute(f"CREATE TEMP TABLE {name} AS {query}")
            target = cfg.data_dir / f"{name}.parquet"
            temporary = target.with_suffix(".parquet.tmp")
            projection = ", ".join(columns)
            db.execute(
                f"COPY (SELECT {projection} FROM {name}) TO {_literal(temporary)} (FORMAT PARQUET)"
            )
            temporary.replace(target)

        centers = ", ".join(
            f"({_literal(name)}, {lat}, {lon})" for name, (lat, lon) in METRO_CENTERS.items()
        )
        business = raw(
            "business",
            {
                "business_id": "VARCHAR",
                "name": "VARCHAR",
                "city": "VARCHAR",
                "state": "VARCHAR",
                "latitude": "DOUBLE",
                "longitude": "DOUBLE",
                "categories": "VARCHAR",
                "attributes": "JSON",
            },
        )
        metros = (
            "TRUE"
            if cfg.metros is None
            else "metro IN (" + ", ".join(_literal(m) for m in cfg.metros) + ")"
        )
        categories = "[" + ", ".join(_literal(c) for c in cfg.categories) + "]::VARCHAR[]"
        write(
            "businesses",
            BUSINESS_COLUMNS,
            f"""
            WITH centers(metro, lat, lon) AS (VALUES {centers}),
            located AS (
                SELECT b.business_id, b.name, b.city, b.state, nearest.metro,
                       b.latitude, b.longitude, string_split(b.categories, ', ') AS categories,
                       CAST(b.attributes AS VARCHAR) AS attributes, nearest.km
                FROM {business} b
                CROSS JOIN LATERAL (
                    SELECT metro, 12742.0 * asin(sqrt(least(1.0, greatest(0.0,
                        pow(sin(radians(lat - b.latitude) / 2), 2)
                        + cos(radians(b.latitude)) * cos(radians(lat))
                        * pow(sin(radians(lon - b.longitude) / 2), 2)
                    )))) AS km
                    FROM centers ORDER BY km, metro LIMIT 1
                ) nearest
                WHERE b.latitude IS NOT NULL AND b.longitude IS NOT NULL
            )
            SELECT {", ".join(BUSINESS_COLUMNS)} FROM located
            WHERE km <= {MAX_METRO_KM} AND {metros}
                AND list_has_any(categories, {categories})
        """,
        )
        review = raw(
            "review",
            {
                "user_id": "VARCHAR",
                "business_id": "VARCHAR",
                "stars": "TINYINT",
                "date": "TIMESTAMP",
            },
        )
        write(
            "interactions",
            INTERACTION_COLUMNS,
            f"""
            SELECT user_id, business_id, stars, date AS ts,
                CASE WHEN date < TIMESTAMP {_literal(cfg.val_start.isoformat())} THEN 'train'
                     WHEN date < TIMESTAMP {_literal(cfg.test_start.isoformat())} THEN 'val'
                     ELSE 'test' END AS split
            FROM {review} SEMI JOIN businesses USING (business_id)
        """,
        )
        user = raw(
            "user",
            {
                "user_id": "VARCHAR",
                "yelping_since": "TIMESTAMP",
                "elite": "VARCHAR",
            },
        )
        write(
            "users",
            USER_COLUMNS,
            f"""
            SELECT user_id, yelping_since,
                list_sort(list_distinct(list_transform(
                    list_filter(string_split(coalesce(elite, ''), ','),
                                lambda token: trim(token) NOT IN ('', 'None')),
                    lambda token: CASE WHEN trim(token) = '20' THEN 2020::SMALLINT
                                  ELSE CAST(trim(token) AS SMALLINT) END
                ))) AS elite_years
            FROM {user} SEMI JOIN interactions USING (user_id)
        """,
        )
        tip = raw(
            "tip",
            {
                "user_id": "VARCHAR",
                "business_id": "VARCHAR",
                "date": "TIMESTAMP",
                "compliment_count": "BIGINT",
            },
        )
        write(
            "tips",
            TIP_COLUMNS,
            f"""
            SELECT user_id, business_id, date AS ts, compliment_count
            FROM {tip} SEMI JOIN businesses USING (business_id)
        """,
        )
        checkin = raw("checkin", {"business_id": "VARCHAR", "date": "VARCHAR"})
        write(
            "checkins",
            CHECKIN_COLUMNS,
            f"""
            WITH expanded AS (
                SELECT business_id, unnest(string_split(date, ',')) AS checkin_date
                FROM {checkin} SEMI JOIN businesses USING (business_id)
            )
            SELECT business_id, CAST(trim(checkin_date) AS TIMESTAMP) AS ts
            FROM expanded WHERE trim(checkin_date) <> ''
        """,
        )
