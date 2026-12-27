"""Replayable state machine. A vote cannot authorize a different plan or round."""

import time

from .policy import (
    MAX_REVIEW,
    ROLES,
    STAGES,
    Refused,
    active,
    allocation,
    digest,
    fields,
    initial,
    measure,
    number,
    read,
    require,
    review_verdict,
    validate,
)
from .votes import BRIEF, check_keys, publish, verify


class Journal:
    def __init__(self, directory):
        self.home = directory
        self.seq = 0
        self.head = "0" * 64
        self.phase = "start"
        self.last = 0
        self.round = 1
        self.decisions = []
        for path in sorted((directory / "events").glob("*.json")):
            require(path.name == self.filename(), "Missing or out-of-order event")
            event = read(path, 16_000_000)
            self.apply(event)

    def filename(self):
        return f"{self.seq:06}.json"

    def record(self, kind, data, now=None):
        path = self.home / "events" / self.filename()
        e = dict(
            previous=self.head,
            at=time.time() if now is None else now,
            kind=kind,
            data=data,
        )
        self.apply(e)
        publish(path, e)

    def packet(self):
        require(self.phase in ROLES, "No pending review")
        return dict(
            role=self.phase,
            brief=BRIEF[self.phase],
            round=self.round,
            session=self.start["session"],
            plan=self.plan,
            keys=self.start["keys"],
            sources=self.start["sources"],
            states=self.states,
            pending=list(active(self.states)),
            review=self.review,
            previous_allocation=self.decisions[-1] if self.decisions else None,
            remaining_seconds=round(self.deadline - self.last, 3),
            expires_at=self.expires(),
            chain=self.head,
        )

    def expires(self):
        # A stale review packet cannot sit idle for hours and still authorize work.
        return min(self.deadline, self.opened + MAX_REVIEW)

    def request_path(self):
        return self.home / f"{self.round:04}-{self.phase}.json"

    def issue(self):
        path = self.request_path()
        packet = self.packet()
        if path.exists():
            require(
                digest(read(path, 16_000_000)) == digest(packet),
                "Changed review packet",
            )
        else:
            publish(path, packet)
        return path

    def apply(self, e):
        fields(e, "previous at kind data")
        at = e["at"]
        require(
            e["previous"] == self.head and number(at) and at >= self.last,
            "Broken history or clock regression",
        )
        kind = e["kind"]
        data = e["data"]
        require(self.phase != "done", "Already closed")
        if kind == "halt":
            require(
                self.phase != "start" and isinstance(data, str) and data.strip(),
                "Invalid stop",
            )
            for s in active(self.states).values():
                s.update(status="stopped", reason=data)
            self.phase = "done"
        else:
            require(kind == self.phase, f"Expected {self.phase}, got {kind}")
            if kind == "start":
                fields(data, "plan sources keys session")
                check_keys(data["keys"])
                self.start = data
                self.plan = validate(data["plan"])
                self.topics = {t["id"]: t for t in self.plan["topics"]}
                self.states = initial(self.plan)
                self.deadline = at + self.plan["wall_seconds"]
                self.opened = at
                self.phase = "reviewer"
                self.review = None
            elif kind in ROLES:
                require(at < self.expires(), "Expired review")
                rows = verify(self.packet(), data, self.home)
                if kind == "reviewer":
                    review_verdict(self.states, rows)
                    self.review = rows
                    self.reviewed_at = at
                    self.phase = "director"
                else:
                    self.selected = allocation(
                        self.plan, self.states, self.review, rows
                    )
                    self.decisions.append(
                        dict(round=self.round, review=self.review, director=rows)
                    )
                    for k, row in rows.items():
                        action = row["action"]
                        status = {"stop": "stopped", "accept": "accepted"}.get(
                            action, "open"
                        )
                        self.states[k].update(status=status, reason=row["reason"])
                    self.phase = "launch" if self.selected else "done"
            elif kind == "launch":
                require(at < self.expires(), "Stale authorization")
                fields(data, self.selected)
                for k, seconds in data.items():
                    require(
                        number(seconds) and 0 < seconds <= self.limit(k, at),
                        "Invalid time allocation",
                    )
                self.leases = data
                self.phase = "results"
            elif kind == "results":
                fields(data, self.selected)
                for k, outcome in data.items():
                    self.finish(k, outcome)
                self.round += 1
                self.review = None
                self.opened = at
                self.phase = "reviewer" if active(self.states) else "done"
            else:
                raise Refused("Unknown event")
        self.last = at
        self.seq += 1
        self.head = digest(e)

    def spec(self, k):
        return self.topics[k]["stages"][self.states[k]["stage"]]

    def limit(self, k, now):
        return min(
            self.deadline - now,
            self.reviewed_at + self.plan["review_seconds"] - now,
            self.spec(k)["seconds"] - self.states[k]["spent"],
        )

    def finish(self, k, outcome):
        fields(outcome, "elapsed code result")
        elapsed = outcome["elapsed"]
        require(
            number(elapsed) and 0 <= elapsed <= self.leases[k], "Invalid billed time"
        )
        s = self.states[k]
        prev = s["history"][-1] if s["history"] else None
        last = prev["result"] if prev and prev["stage"] == s["stage"] else None
        r = outcome["result"]
        code = outcome["code"]
        verdict = f"worker stopped (exit {code})"
        if code in (0, 124):
            try:
                require(r is not None, "Missing or invalid result")
                require(
                    code == 0 or r.get("status") == "checkpoint",
                    "Timeout without checkpoint",
                )
                verdict = measure(self.topics[k], r, last)
            except (ValueError, TypeError, AttributeError) as exc:
                verdict = str(exc)
        s["spent"] += elapsed
        if verdict == "review" and s["spent"] >= self.spec(k)["seconds"]:
            verdict = "Stage exhausted without completion"
        s["history"].append(
            dict(round=self.round, stage=s["stage"], verdict=verdict, **outcome)
        )
        s["reason"] = verdict
        if verdict == "pass":
            s["stage"] = (*STAGES, "final")[STAGES.index(s["stage"]) + 1]
            s["spent"] = 0
        elif verdict != "review":
            s["status"] = "stopped"

    def summary(self):
        return dict(
            phase=self.phase,
            round=self.round,
            head=self.head,
            deadline=self.deadline,
            objective=self.plan["objective"],
            topics=self.states,
            decisions=self.decisions,
        )
