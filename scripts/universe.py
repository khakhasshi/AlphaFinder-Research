"""Count PIT universe-days, label gaps and split-boundary effects, without L4."""

import duckdb
import os
from pathlib import Path

from dataset import DATA, MAIN, put, write_rows


def main():
    # Only the 20-session eligibility filter needs pre-2012 data in this census.
    # Pass overlapping dates only for L1/L2, as in the actual search panel.
    with duckdb.connect(
        str(Path(os.environ["ALPHAFINDER_CLEAN_DIR"]) / "us_equity_clean.duckdb"),
        read_only=True,
    ) as con:
        con.execute("SET threads=2")
        con.execute("SET memory_limit='2GB'")
        con.execute("SET preserve_insertion_order=false")
        rows = con.execute("""
            WITH interval_pit AS (
                SELECT entity_id, start_date, end_date
                FROM union_pit_intervals_clean
                WHERE index_name IN ('SP500','NDX100','R2000') AND entity_id IS NOT NULL
                  AND start_date <= DATE '2024-06-28' AND end_date >= DATE '2012-01-03'
            ), stocks AS (
                SELECT d.date, d.entity_id, otc, is_zero_vol, lag(raw_c) OVER seq AS price,
                    avg(dollar_vol) OVER adv AS adv20, count(dollar_vol) OVER adv AS observations,
                    lead(tr_o) OVER seq AS entry_px, lead(tr_o,6) OVER seq AS open_px,
                    lead(tr_c,5) OVER seq AS close_px, lead(d.date,6) OVER seq AS open_day,
                    lead(d.date,5) OVER seq AS close_day
                FROM daily_clean d SEMI JOIN (SELECT DISTINCT entity_id FROM interval_pit) u USING (entity_id)
                WHERE d.date BETWEEN DATE '2011-01-01' AND DATE '2024-06-28'
                WINDOW seq AS (PARTITION BY d.entity_id ORDER BY d.date),
                       adv AS (PARTITION BY d.entity_id ORDER BY d.date ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING)
            ), pool AS (
                SELECT s.*,
                    CASE WHEN s.date < DATE '2019-01-01' THEN 'L1'
                         WHEN s.date < DATE '2022-01-01' THEN 'L2' ELSE 'L3' END AS tier,
                    CASE WHEN s.date < DATE '2022-01-01' THEN DATE '2021-12-31' ELSE DATE '2024-06-28' END AS cap
                FROM stocks s SEMI JOIN interval_pit p ON s.entity_id=p.entity_id AND s.date BETWEEN p.start_date AND p.end_date
                WHERE s.date>=DATE '2012-01-03' AND price >= 5 AND adv20>=5000000 AND observations>=5
                    AND NOT coalesce(otc,false) AND NOT coalesce(is_zero_vol,false)
            ), labels AS (
                SELECT *, coalesce(CASE WHEN open_day<=cap THEN open_px END,
                                    CASE WHEN close_day<=cap THEN close_px END) AS exit_px,
                         (open_day<=cap AND open_px IS NOT NULL) AS has_open
                FROM pool
            ), per_day AS (
                SELECT tier, date, count(*) AS n,
                    count(*) FILTER (WHERE entry_px>0 AND exit_px>0) AS n_valid,
                    count(*) FILTER (WHERE entry_px>0 AND exit_px>0 AND NOT coalesce(has_open,false)) AS fallback,
                    count(*) FILTER (WHERE entry_px>0 AND exit_px>0 AND
                        (CASE WHEN has_open THEN open_day ELSE close_day END) > DATE '2018-12-31' AND tier='L1') AS cross_boundary,
                    count(*) FILTER (WHERE entry_px>0 AND exit_px>0 AND exit_px/entry_px NOT BETWEEN .05 AND 6) AS clipped
                FROM labels GROUP BY tier,date
            ) SELECT * FROM per_day ORDER BY date
        """)
        keys = [x[0] for x in rows.description]
        daily = [dict(zip(keys, row)) for row in rows.fetchall()]
    result = {}
    for tier in ("L1", "L2", "L3"):
        part = [r for r in daily if r["tier"] == tier]
        counts = sorted(r["n"] for r in part)
        result[tier] = dict(
            days=len(part),
            start=str(part[0]["date"]),
            end=str(part[-1]["date"]),
            minN=counts[0],
            maxN=counts[-1],
            medianN=(counts[len(part) // 2] + counts[(len(part) - 1) // 2]) / 2,
            crossDays=sum(r["cross_boundary"] > 0 for r in part),
            **{k: sum(r[k] for r in part) for k in keys[2:]},
        )
    put(DATA / "universe.json", result)
    write_rows(DATA / "universe_by_date.csv", daily)
    print(result)


if __name__ == "__main__":
    main()
