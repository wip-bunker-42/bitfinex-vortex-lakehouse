"""Validated, inclusive boundary handling shared by both liquidation workers."""

import math


def liquidation_event(raw: list) -> tuple[list, tuple]:
    row = raw[0] if isinstance(raw, list) and raw and isinstance(raw[0], list) else raw
    if (
        not isinstance(row, list)
        or len(row) < 12
        or type(row[1]) is not int
        or type(row[2]) is not int
        or not isinstance(row[4], str)
        or not row[4]
        or any(type(row[i]) not in (int, float) or not math.isfinite(row[i]) for i in (5, 6))
        or any(row[i] is not None and type(row[i]) is not int for i in (8, 9))
        or (
            row[11] is not None
            and (type(row[11]) not in (int, float) or not math.isfinite(row[11]))
        )
    ):
        raise ValueError(f"Malformed liquidation event: {str(raw)[:160]}")
    return row, (row[1], row[2], row[4], row[8] or 0, row[9] or 0, row[5], row[6], row[11])


class LiquidationPages:
    """Advance only after replaying a short page's terminal millisecond."""

    def __init__(
        self, cursor: int, end_ms: int, limit: int, resume_rows: list[list] | None = None,
    ) -> None:
        self.cursor = cursor
        self.end_ms = end_ms
        self.limit = limit
        self.seen = {
            key for _, key in map(liquidation_event, resume_rows or []) if key[1] == cursor
        }
        self.pending: list[list] = []

    def accept(self, raw_rows: list) -> tuple[list[list], int, list[int]] | None:
        events = [liquidation_event(raw) for raw in raw_rows]
        overflow: list[int] = []
        if not events:
            next_cursor = self.end_ms
        else:
            in_range = [(row, key) for row, key in events if self.cursor <= key[1] < self.end_ms]
            if not in_range and max(key[1] for _, key in events) < self.cursor:
                raise ValueError(f"Liquidation page did not reach requested cursor {self.cursor}")
            if not in_range:
                next_cursor = self.end_ms
            else:
                new_count = 0
                for row, key in in_range:
                    if key not in self.seen:
                        self.seen.add(key)
                        self.pending.append(row)
                        new_count += 1
                last = max(key[1] for _, key in in_range)
                first = min(key[1] for _, key in events)
                if len(events) >= self.limit and (last == self.cursor or last == first):
                    overflow.append(last)
                    next_cursor = last + 1
                elif last > self.cursor:
                    next_cursor = last
                elif len(self.seen) >= self.limit:
                    overflow.append(last)
                    next_cursor = last + 1
                elif new_count:
                    # These events become durable together with the next distinct cursor.
                    return None
                else:
                    next_cursor = last + 1

        self.cursor = next_cursor
        self.seen = {key for key in self.seen if key[1] == next_cursor}
        batch, self.pending = self.pending, []
        return batch, next_cursor, overflow
